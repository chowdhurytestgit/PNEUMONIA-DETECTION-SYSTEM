import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

from config import MODEL_PATH
from gradcam.gradcam import GradCAM


# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="MedVision AI",
    page_icon="🩺",
    layout="wide"
)


# ==========================================================
# Load Model
# ==========================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()
gradcam = GradCAM(model)


# ==========================================================
# Sidebar
# ==========================================================

with st.sidebar:

    st.title("🩺 MedVision AI")

    st.markdown("---")

    st.header("About Model")

    st.write("**Architecture:** EfficientNetB0")

    st.write("**Framework:** TensorFlow 2.19")

    st.write("**Transfer Learning:** ✅")

    st.write("**Fine Tuned:** ✅")

    st.write("**Input Size:** 224 × 224")

    st.write("**Classes:**")

    st.write("- NORMAL")

    st.write("- PNEUMONIA")

    st.markdown("---")

    st.header("Model Performance")

    st.metric("Accuracy", "88.30%")

    st.metric("Precision", "90.75%")

    st.metric("Recall", "90.51%")

    st.metric("ROC AUC", "94.92%")

    st.markdown("---")

    st.info(
        "This project is developed for educational purposes only."
    )


# ==========================================================
# Title
# ==========================================================

st.title("🩺 MedVision AI")

st.write(
    "AI-powered Chest X-ray Pneumonia Detection using Deep Learning."
)

st.markdown("---")


# ==========================================================
# File Upload
# ==========================================================

uploaded_file = st.file_uploader(
    "Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================================
# Prediction
# ==========================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    original = np.array(image)

    resized = cv2.resize(
        original,
        (224, 224)
    )

    img = resized.astype(np.float32)

    img = preprocess_input(img)

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)

    class_index = np.argmax(prediction)

    confidence = float(prediction[0][class_index])

    class_names = [
        "NORMAL",
        "PNEUMONIA"
    ]

    col1, col2 = st.columns(2)

    # ======================================================
    # Left Side
    # ======================================================

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            original,
            use_container_width=True
        )

        st.markdown("---")

        st.subheader("Prediction")

        if class_index == 0:

            st.success("Prediction : NORMAL")

        else:

            st.error("Prediction : PNEUMONIA")

        st.metric(
            "Confidence Score",
            f"{confidence*100:.2f}%"
        )

        st.progress(confidence)

        if confidence >= 0.90:

            st.success("High Confidence Prediction")

        elif confidence >= 0.75:

            st.warning("Medium Confidence Prediction")

        else:

            st.error("Low Confidence Prediction")

    # ======================================================
    # Right Side
    # ======================================================

    with col2:

        st.subheader("Prediction Probability")

        fig, ax = plt.subplots(figsize=(6,4))

        ax.bar(
            class_names,
            prediction[0]
        )

        ax.set_ylim([0, 1])

        ax.set_ylabel("Probability")

        ax.set_title("Class Probability")

        st.pyplot(fig)

    # ======================================================
    # GradCAM
    # ======================================================

    st.markdown("---")

    st.subheader("Grad-CAM Visualization")

    heatmap = gradcam.compute_heatmap(img)

    overlay = GradCAM.overlay(
        original,
        heatmap
    )

    col3, col4 = st.columns(2)

    with col3:

        st.image(
            original,
            caption="Original Image",
            use_container_width=True
        )

    with col4:

        st.image(
            overlay,
            caption="Grad-CAM Heatmap",
            use_container_width=True
        )

    # ======================================================
    # Probability Table
    # ======================================================

    st.markdown("---")

    st.subheader("Prediction Scores")

    st.dataframe(
        {
            "Class": class_names,
            "Probability": [
                round(float(prediction[0][0]), 4),
                round(float(prediction[0][1]), 4)
            ]
        },
        use_container_width=True
    )

    # ======================================================
    # Disclaimer
    # ======================================================

    st.markdown("---")

    st.warning(
        """
        **Medical Disclaimer**

        This AI model is intended for educational and research purposes only.

        It should **NOT** be used as a replacement for professional medical diagnosis.

        Please consult a qualified radiologist or physician for clinical decisions.
        """
    )