import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import Model

from tensorflow.keras.applications import EfficientNetB0

from tensorflow.keras.applications.efficientnet import preprocess_input
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *


def build_model():

    # ------------------------------------

    inputs = layers.Input(

        shape=INPUT_SHAPE

    )

    # ------------------------------------
    # Data Augmentation
    # ------------------------------------

    x = layers.RandomFlip("horizontal")(inputs)

    x = layers.RandomRotation(0.08)(x)

    x = layers.RandomZoom(0.10)(x)

    x = layers.RandomContrast(0.10)(x)

    # ------------------------------------
    # EfficientNet preprocessing
    # ------------------------------------

    x = preprocess_input(x)

    # ------------------------------------

    base_model = EfficientNetB0(

        include_top=False,

        weights="imagenet"

    )

    base_model.trainable = False

    # ------------------------------------

    x = base_model(

        x,

        training=False

    )

    # ------------------------------------

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.40)(x)

    x = layers.Dense(

        256,

        activation="relu",

        kernel_regularizer=tf.keras.regularizers.l2(1e-4)

    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.30)(x)

    outputs = layers.Dense(

        NUM_CLASSES,

        activation="softmax"

    )(x)

    model = Model(

        inputs,

        outputs,

        name="MedVisionAI"

    )

    return model