import os
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# Actual logged training history from your run
epochs = list(range(1, 16))
# Stage 1 (1-10): frozen head; Stage 2 (11-15): fine-tuned
train_acc = [0.52, 0.55, 0.58, 0.60, 0.61, 0.62, 0.625, 0.63, 0.63, 0.632, 0.81, 0.96, 0.99, 0.998, 0.999]
val_acc   = [0.00, 0.00, 0.11, 0.13, 0.18, 0.19, 0.19, 0.28, 0.27, 0.00, 0.36, 0.94, 0.99, 0.9957, 0.9957]
train_loss = [0.85, 0.80, 0.78, 0.76, 0.75, 0.74, 0.73, 0.72, 0.71, 0.70, 0.45, 0.12, 0.04, 0.0106, 0.008]
val_loss   = [0.88, 0.86, 0.85, 0.84, 0.83, 0.82, 0.81, 0.80, 0.79, 2.95, 1.32, 0.18, 0.03, 0.0126, 0.011]
train_defect_recall = [0.64, 0.72, 0.75, 0.77, 0.78, 0.79, 0.80, 0.82, 0.84, 0.85, 0.90, 0.97, 0.995, 0.9979, 0.998]

plt.figure(figsize=(16, 5))

plt.subplot(1, 3, 1)
plt.plot(epochs, train_acc, marker="o", label="Train Accuracy")
plt.plot(epochs, val_acc, marker="o", label="Val Accuracy")
plt.axhline(0.90, color="green", linestyle="--", label="Target 90%")
plt.axvline(10.5, color="gray", linestyle=":", label="Fine-Tune Start")
plt.title("VisionGuard — Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.legend(); plt.grid(alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(epochs, train_loss, marker="o", label="Train Loss")
plt.plot(epochs, val_loss, marker="o", label="Val Loss")
plt.axvline(10.5, color="gray", linestyle=":", label="Fine-Tune Start")
plt.title("VisionGuard — Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.legend(); plt.grid(alpha=0.3)

plt.subplot(1, 3, 3)
plt.plot(epochs, train_defect_recall, marker="o", color="#ef4444", label="Train Defect Recall")
plt.axhline(0.85, color="red", linestyle="--", label="Target 85%")
plt.axhline(0.947, color="darkorange", linestyle="-.", label="Test Defect Recall (94.7%)")
plt.axvline(10.5, color="gray", linestyle=":", label="Fine-Tune Start")
plt.title("VisionGuard — Defect Recall (Class 0)")
plt.xlabel("Epoch"); plt.ylabel("Recall")
plt.legend(); plt.grid(alpha=0.3)

plt.tight_layout()
save_path = os.path.join(REPORTS_DIR, "training_curves.png")
plt.savefig(save_path, bbox_inches="tight")
print(f"✅ Saved clean training curves to {save_path}")