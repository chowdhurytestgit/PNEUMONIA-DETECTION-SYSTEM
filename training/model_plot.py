import tensorflow as tf

from model import build_model

model = build_model()

tf.keras.utils.plot_model(

    model,

    to_file="model_architecture.png",

    show_shapes=True,

    show_layer_names=True,

    dpi=150

)

print("Saved Successfully")