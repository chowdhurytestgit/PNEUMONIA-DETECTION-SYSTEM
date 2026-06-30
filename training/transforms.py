import tensorflow as tf

augmentation = tf.keras.Sequential(

    [

        tf.keras.layers.RandomFlip("horizontal"),

        tf.keras.layers.RandomRotation(0.08),

        tf.keras.layers.RandomZoom(0.15),

        tf.keras.layers.RandomContrast(0.15),

    ],

    name="augmentation"

)