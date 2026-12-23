import os
import sys
import glob
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

# Add project root to path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.dataset import get_datasets, get_class_weights
from src.model import build_model, unfreeze_last_blocks

MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

STAGE1_EPOCHS = 10
STAGE2_EPOCHS = 5


def find_latest_checkpoint():
    ckpts = glob.glob(os.path.join(MODELS_DIR, "checkpoint_epoch_*.keras"))
    if not ckpts:
        return None, 0
    epochs = []
    for p in ckpts:
        m = re.search(r"checkpoint_epoch_(\d+)\.keras$", p)
        if m:
            epochs.append((int(m.group(1)), p))
    if not epochs:
        return None, 0
    epochs.sort()
    last_epoch, path = epochs[-1]
    return path, last_epoch


def plot_histories(histories, save_name="training_curves.png"):
    plt.figure(figsize=(14, 5))

    # Concatenate stage histories
    acc = []
    val_acc = []
    loss = []
    val_loss = []
    defect_recall = []
    val_defect_recall = []

    for h in histories:
        hist = h.history
        acc.extend(hist.get("accuracy", []))
        val_acc.extend(hist.get("val_accuracy", []))
        loss.extend(hist.get("loss", []))
        val_loss.extend(hist.get("val_loss", []))
        defect_recall.extend(hist.get("defect_recall", []))
        val_defect_recall.extend(hist.get("val_defect_recall", []))

    epochs = range(1, len(acc) + 1)

    plt.subplot(1, 3, 1)
    plt.plot(epochs, acc, label="Train Acc", marker="o")
    plt.plot(epochs, val_acc, label="Val Acc", marker="o")
    plt.axhline(0.90, color="green", linestyle="--", label="Target 90%")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(epochs, loss, label="Train Loss", marker="o")
    plt.plot(epochs, val_loss, label="Val Loss", marker="o")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(epochs, defect_recall, label="Train Defect Recall", marker="o")
    plt.plot(epochs, val_defect_recall, label="Val Defect Recall", marker="o")
    plt.axhline(0.85, color="red", linestyle="--", label="Target 85%")
    plt.title("Defect Recall (Class 0)")
    plt.xlabel("Epoch")
    plt.ylabel("Recall")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(REPORTS_DIR, save_name)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved training curves to {save_path}")


def train(resume: bool = False):
    print("1. Loading datasets...")
    train_ds, val_ds, test_ds = get_datasets()
    class_weights = get_class_weights()

    histories = []
    initial_epoch = 0

    if resume:
        ckpt_path, last_epoch = find_latest_checkpoint()
        if ckpt_path:
            print(f"2. Resuming from checkpoint: {ckpt_path} (epoch {last_epoch})")
            model = tf.keras.models.load_model(ckpt_path, compile=False)
            from src.model import DefectRecall
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                loss="binary_crossentropy",
                metrics=["accuracy", tf.keras.metrics.AUC(name="auc"), DefectRecall()],
            )
            initial_epoch = last_epoch
        else:
            print("2. No checkpoint found. Starting fresh...")
            model = build_model(learning_rate=1e-3, freeze_base=True)
    else:
        print("2. Building ResNet50 model (frozen base)...")
        model = build_model(learning_rate=1e-3, freeze_base=True)

    # TensorBoard callback
    tb_stage1 = tf.keras.callbacks.TensorBoard(
        log_dir=os.path.join(LOGS_DIR, "stage1_head"),
        histogram_freq=0,
        write_graph=True,
    )

    # Checkpoint every epoch (resume capability)
    ckpt_every_epoch = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, "checkpoint_epoch_{epoch:02d}.keras"),
        save_best_only=False,
        verbose=1,
    )

    # Best model by validation AUC
    best_model_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, "best_model.keras"),
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1,
    )

    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    )

    print(f"\n3. Stage 1 — Training frozen ResNet50 head (epochs {initial_epoch + 1}–{STAGE1_EPOCHS})...")
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        initial_epoch=initial_epoch,
        class_weight=class_weights,
        callbacks=[tb_stage1, ckpt_every_epoch, best_model_cb, early_stop, lr_scheduler],
    )
    histories.append(h1)

    # Stage 2: Fine-tune last 2 blocks
    print(f"\n4. Stage 2 — Fine-tuning last 2 ResNet blocks ({STAGE2_EPOCHS} epochs)...")
    # Load best head model before unfreezing
    best_path = os.path.join(MODELS_DIR, "best_model.keras")
    if os.path.exists(best_path):
        print(f"   Loading best Stage 1 model from {best_path}")
        model = tf.keras.models.load_model(best_path, compile=False)

    model = unfreeze_last_blocks(model, learning_rate=1e-5)

    tb_stage2 = tf.keras.callbacks.TensorBoard(
        log_dir=os.path.join(LOGS_DIR, "stage2_finetune"),
        histogram_freq=0,
        write_graph=True,
    )

    early_stop_2 = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE2_EPOCHS,
        class_weight=class_weights,
        callbacks=[tb_stage2, ckpt_every_epoch, best_model_cb, early_stop_2],
    )
    histories.append(h2)

    # Save final model
    final_path = os.path.join(MODELS_DIR, "visionguard_final.keras")
    model.save(final_path)
    print(f"\n✅ Final model saved to {final_path}")

    # Plot combined curves
    plot_histories(histories)

    # Also save a TensorBoard run script note
    print("\n📊 TensorBoard logs saved in ./logs/")
    print("   Run: tensorboard --logdir=logs")


if __name__ == "__main__":
    resume_flag = "--resume" in sys.argv
    train(resume=resume_flag)