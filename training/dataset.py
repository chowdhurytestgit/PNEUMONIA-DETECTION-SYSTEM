import tensorflow as tf
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *

AUTOTUNE = tf.data.AUTOTUNE


def load_dataset(path, shuffle=True):

    dataset = tf.keras.utils.image_dataset_from_directory(

        path,

        image_size=IMG_SIZE,

        batch_size=BATCH_SIZE,

        label_mode="categorical",

        shuffle=shuffle,

        seed=SEED

    )

    dataset = dataset.prefetch(AUTOTUNE)

    return dataset