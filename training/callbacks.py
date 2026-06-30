import os
import tensorflow as tf

from config import *

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def get_callbacks():

    return [

        tf.keras.callbacks.ModelCheckpoint(

            filepath=MODEL_PATH,

            monitor="val_accuracy",

            save_best_only=True,

            mode="max",

            verbose=1

        ),

        tf.keras.callbacks.EarlyStopping(

            monitor="val_loss",

            patience=5,

            restore_best_weights=True,

            verbose=1

        ),

        tf.keras.callbacks.ReduceLROnPlateau(

            monitor="val_loss",

            factor=0.2,

            patience=2,

            min_lr=1e-6,

            verbose=1

        ),

        tf.keras.callbacks.CSVLogger(

            os.path.join(REPORT_DIR, "training_log.csv")

        ),

        tf.keras.callbacks.TensorBoard(

            log_dir=LOG_DIR

        )

    ]