import tensorflow as tf
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *

from training.dataset import load_dataset
from training.callbacks import get_callbacks
from training.class_weights import get_class_weights

# ==========================================
# Load Dataset
# ==========================================

train_ds = load_dataset(TRAIN_DIR)
valid_ds = load_dataset(VALID_DIR)

class_weights = get_class_weights(train_ds)

# ==========================================
# Load Best Model
# ==========================================

model = tf.keras.models.load_model(MODEL_PATH)

print("\nBest model loaded.")

# ==========================================
# Find EfficientNet
# ==========================================

base_model = None

for layer in model.layers:
    if "efficientnet" in layer.name.lower():
        base_model = layer
        break

if base_model is None:
    raise ValueError("EfficientNet backbone not found.")

print(f"\nBackbone: {base_model.name}")

# ==========================================
# Unfreeze Backbone
# ==========================================

base_model.trainable = True

for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False

print("\nTrainable Layers")

trainable = 0

for layer in base_model.layers:

    if layer.trainable:
        trainable += 1

print(trainable)

# ==========================================
# Compile Again
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(

        learning_rate=FINE_TUNE_LR

    ),

    loss=tf.keras.losses.CategoricalCrossentropy(

        label_smoothing=0.1

    ),

    metrics=[

        "accuracy",

        tf.keras.metrics.Precision(name="precision"),

        tf.keras.metrics.Recall(name="recall"),

        tf.keras.metrics.AUC(name="auc")

    ]

)

# ==========================================
# Fine Tune
# ==========================================

history = model.fit(

    train_ds,

    validation_data=valid_ds,

    epochs=FINE_TUNE_EPOCHS,

    class_weight=class_weights,

    callbacks=get_callbacks(),

    verbose=1

)

print("\nFine-tuning completed.")

model.save(MODEL_PATH)

print("Updated model saved.")