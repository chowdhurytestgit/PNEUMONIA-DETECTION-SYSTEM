import os
import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications.efficientnet import preprocess_input
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *
from gradcam import *

os.makedirs("outputs", exist_ok=True)

IMAGE_PATH = "sample.jpg"

# --------------------------------

model = tf.keras.models.load_model(MODEL_PATH)

# --------------------------------

image = cv2.imread(IMAGE_PATH)

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

original = image.copy()

image = cv2.resize(image, (224, 224))

img = image.astype(np.float32)

img = preprocess_input(img)

img = np.expand_dims(img, axis=0)

# --------------------------------

prediction = model.predict(img, verbose=0)

class_id = np.argmax(prediction)

confidence = prediction[0][class_id]

classes = [

    "NORMAL",

    "PNEUMONIA"

]

print("=" * 50)

print("Prediction :", classes[class_id])

print("Confidence :", confidence)

print("=" * 50)

# --------------------------------

gradcam = GradCAM(model)

heatmap = gradcam.compute_heatmap(img)

overlay = GradCAM.overlay(
    original,
    heatmap
)

# --------------------------------

cv2.imwrite(

    "outputs/heatmap.png",

    np.uint8(255 * heatmap)

)

cv2.imwrite(

    "outputs/overlay.png",

    cv2.cvtColor(

        overlay,

        cv2.COLOR_RGB2BGR

    )

)

print("\nGradCAM Saved Successfully!")