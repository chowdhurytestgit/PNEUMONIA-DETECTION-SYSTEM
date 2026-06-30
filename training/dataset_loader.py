import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import tensorflow as tf

from config import *

AUTOTUNE = tf.data.AUTOTUNE


def prepare_dataset(dataset):

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def load_dataset(directory, shuffle=True):

    dataset = tf.keras.utils.image_dataset_from_directory(

        directory,

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        label_mode="int",

        shuffle=shuffle,

        seed=RANDOM_STATE

    )

    dataset = prepare_dataset(dataset)

    return dataset