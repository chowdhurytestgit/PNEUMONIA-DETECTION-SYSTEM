import tensorflow as tf
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *

from training.dataset import load_dataset
from training.model import build_model
from training.callbacks import get_callbacks
from training.class_weights import get_class_weights

# ==================================================
# Load Dataset
# ==================================================

train_ds = load_dataset(TRAIN_DIR)

valid_ds = load_dataset(VALID_DIR)

# ==================================================
# Compute Class Weights
# ==================================================

class_weights = get_class_weights(train_ds)

print("\nClass Weights")
print(class_weights)

# ==================================================
# Build Model
# ==================================================

model = build_model()

# ==================================================
# Compile
# ==================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(

        learning_rate=LEARNING_RATE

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

model.summary()

# ==================================================
# Stage 1 Training
# ==================================================

history = model.fit(

    train_ds,

    validation_data=valid_ds,

    epochs=EPOCHS_STAGE1,

    class_weight=class_weights,

    callbacks=get_callbacks(),

    verbose=1

)

print("\nStage 1 Training Completed!")

model.save(MODEL_PATH)

print("\nModel Saved Successfully!")