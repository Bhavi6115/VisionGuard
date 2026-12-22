import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models, metrics


class DefectRecall(tf.keras.metrics.Metric):
    """
    Custom metric tracking Recall for the DEFECTIVE class (label = 0).
    Task 2 requires Defect Recall > 85%.
    """
    def __init__(self, name="defect_recall", **kwargs):
        super().__init__(name=name, **kwargs)
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.fn = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred > 0.5, tf.float32)

        is_defect = 1.0 - y_true               # Defect is label 0
        predicted_defect = 1.0 - y_pred        # Predicted label 0

        self.tp.assign_add(tf.reduce_sum(is_defect * predicted_defect))
        self.fn.assign_add(tf.reduce_sum(is_defect * (1.0 - predicted_defect)))

    def result(self):
        return self.tp / (self.tp + self.fn + tf.keras.backend.epsilon())

    def reset_state(self):
        self.tp.assign(0.0)
        self.fn.assign(0.0)


def build_model(learning_rate: float = 1e-3, freeze_base: bool = True):
    """
    Builds ResNet50 transfer learning model for binary defect classification.
    Label 0 = DEFECTIVE (def_front), Label 1 = NORMAL (ok_front)
    """
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )
    base_model.trainable = not freeze_base

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            metrics.AUC(name="auc"),
            DefectRecall(),
        ],
    )
    return model


def unfreeze_last_blocks(model, learning_rate: float = 1e-5):
    """
    Fine-tuning stage: unfreezes the last 2 blocks of ResNet50
    and recompiles with a very small learning rate.
    """
    base_model = model.layers[0]
    base_model.trainable = True

    # ResNet50 last 2 blocks start at conv4_block1_1_conv
    set_trainable = False
    for layer in base_model.layers:
        if layer.name == "conv4_block1_1_conv":
            set_trainable = True
        layer.trainable = set_trainable

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            metrics.AUC(name="auc"),
            DefectRecall(),
        ],
    )
    return model


if __name__ == "__main__":
    print("Testing VisionGuard ResNet50 model...")
    model = build_model()
    model.summary()