import argparse
import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
IMG_SIZE = (224, 224)


def load_inference_model(model_path=None):
    if model_path is None:
        candidates = [
            os.path.join(MODELS_DIR, "visionguard_final.keras"),
            os.path.join(MODELS_DIR, "best_model.keras"),
        ]
        for c in candidates:
            if os.path.exists(c):
                model_path = c
                break
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model file not found. Train first or pass --model path/to/model.keras"
        )
    return tf.keras.models.load_model(model_path, compile=False), model_path


def predict_single_image(image_path: str, model_path: str = None):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    model, used_model = load_inference_model(model_path)

    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize(IMG_SIZE)
    arr = np.array(img_resized).astype("float32") / 255.0
    batch = np.expand_dims(arr, axis=0)

    # Model outputs P(NORMAL) because label 1 = ok_front (NORMAL)
    prob_normal = float(model.predict(batch, verbose=0)[0][0])
    prob_defect = 1.0 - prob_normal

    if prob_defect >= 0.5:
        label = "DEFECTIVE"
        confidence = prob_defect
    else:
        label = "NORMAL"
        confidence = prob_normal

    return {
        "image": image_path,
        "model_used": used_model,
        "prediction": label,
        "confidence": confidence,
        "prob_defective": prob_defect,
        "prob_normal": prob_normal,
    }


def main():
    parser = argparse.ArgumentParser(
        description="VisionGuard CLI — Predict DEFECTIVE vs NORMAL for a single product image"
    )
    parser.add_argument("--image", "-i", required=True, help="Path to input image")
    parser.add_argument("--model", "-m", default=None, help="Optional path to .keras model file")
    args = parser.parse_args()

    result = predict_single_image(args.image, args.model)

    print("=" * 55)
    print(" VisionGuard — Single-Image Inference")
    print("=" * 55)
    print(f"Image       : {result['image']}")
    print(f"Model       : {result['model_used']}")
    print(f"Prediction  : {result['prediction']}")
    print(f"Confidence  : {result['confidence'] * 100:.2f}%")
    print(f"Defective P : {result['prob_defective']:.4f}")
    print(f"Normal P    : {result['prob_normal']:.4f}")
    print("=" * 55)


if __name__ == "__main__":
    main()