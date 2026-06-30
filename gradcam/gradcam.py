import tensorflow as tf
import numpy as np
import cv2


class GradCAM:

    def __init__(self, model):

        self.model = model

        # ----------------------------------------------------
        # Find EfficientNet backbone
        # ----------------------------------------------------

        self.backbone = None

        for layer in model.layers:

            if isinstance(layer, tf.keras.Model):

                if "efficientnet" in layer.name.lower():

                    self.backbone = layer
                    break

        if self.backbone is None:
            raise ValueError("EfficientNet backbone not found.")

        # ----------------------------------------------------
        # Last convolution layer
        # ----------------------------------------------------

        self.last_conv = self.backbone.get_layer("top_conv")

        print("\nBackbone :", self.backbone.name)
        print("Last Conv:", self.last_conv.name)

        # ----------------------------------------------------
        # Feature extractor
        # ----------------------------------------------------

        self.feature_extractor = tf.keras.Model(

            inputs=self.backbone.input,

            outputs=self.last_conv.output

        )

        # ----------------------------------------------------
        # Classifier head
        # Everything AFTER EfficientNet
        # ----------------------------------------------------

        backbone_output = self.backbone.output

        x = backbone_output

        start = False

        for layer in self.model.layers:

            if layer.name == self.backbone.name:
                start = True
                continue

            if start:
                x = layer(x)

        self.classifier = tf.keras.Model(

            inputs=self.backbone.output,

            outputs=x

        )

    # =========================================================

    def compute_heatmap(self, image):

        with tf.GradientTape() as tape:

            feature_maps = self.feature_extractor(image)

            tape.watch(feature_maps)

            predictions = self.classifier(feature_maps)

            class_index = tf.argmax(predictions[0])

            loss = predictions[:, class_index]

        grads = tape.gradient(loss, feature_maps)

        pooled_grads = tf.reduce_mean(

            grads,

            axis=(0, 1, 2)

        )

        feature_maps = feature_maps[0]

        heatmap = tf.reduce_sum(

            feature_maps * pooled_grads,

            axis=-1

        )

        heatmap = tf.maximum(heatmap, 0)

        heatmap /= tf.reduce_max(heatmap) + 1e-8

        return heatmap.numpy()

    # =========================================================

    @staticmethod
    def overlay(image, heatmap):

        heatmap = cv2.resize(
            heatmap,
            (image.shape[1], image.shape[0])
        )

        heatmap = np.uint8(255 * heatmap)

        heatmap = cv2.GaussianBlur(
            heatmap,
            (11, 11),
            0
        )

        heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        overlay = cv2.addWeighted(
            image,
            0.65,
            heatmap,
            0.35,
            0
        )

        return overlay