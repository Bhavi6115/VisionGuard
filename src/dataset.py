import os
import glob
import numpy as np
import tensorflow as tf

# --- BULLETPROOF PATH FINDER ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "casting_data")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
IMG_EXTS = ("*.jpeg", "*.jpg", "*.png", "*.bmp")

def _count_images(folder):
    total = 0
    for ext in IMG_EXTS:
        total += len(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    return total

def get_datasets(validation_split=0.15):
    train_dir = os.path.join(DATA_DIR, "train")
    test_dir = os.path.join(DATA_DIR, "test")

    # Data augmentation (train only)
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ])

    # 1. Train / Val split from train folder
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=validation_split,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=validation_split,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False,
    )

    # 2. Official test set
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False,
    )

    print("Class names:", train_ds.class_names)
    # In alphabetic order: def_front = 0, ok_front = 1
    # So label 0 = DEFECTIVE, label 1 = NORMAL

    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

    # Apply augmentation ONLY on train
    train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
    test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds


def get_class_weights():
    """
    Returns class weights dict.
    Label 0 = def_front (Defective) -> weight boosted so Recall > 85%
    Label 1 = ok_front  (Normal)
    """
    def_count = _count_images(os.path.join(DATA_DIR, "train", "def_front"))
    ok_count = _count_images(os.path.join(DATA_DIR, "train", "ok_front"))
    total = def_count + ok_count

    # Slightly extra boost on Defective (index 0) to meet Recall > 85% requirement
    w_def = (total / (2.0 * max(def_count, 1))) * 1.15
    w_ok = (total / (2.0 * max(ok_count, 1)))

    print(f"Defective: {def_count} | Normal: {ok_count}")
    print(f"Class weights -> DEFECTIVE(0): {w_def:.2f}, NORMAL(1): {w_ok:.2f}")
    return {0: w_def, 1: w_ok}


if __name__ == "__main__":
    train_ds, val_ds, test_ds = get_datasets()
    weights = get_class_weights()
    for images, labels in train_ds.take(1):
        print("\n✅ Batch shape:", images.shape, "| Labels:", labels.shape)