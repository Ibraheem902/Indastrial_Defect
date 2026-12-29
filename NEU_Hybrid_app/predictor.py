
import numpy as np
import joblib
import tensorflow as tf

from skimage.color import rgb2gray
from skimage.feature import hog
from PIL import Image


class HybridPredictor:

    def __init__(self, models_dir="models"):

        # Load Hybrid Model components
        self.artifacts = joblib.load(
            f"{models_dir}/Hybrid_HOG_MobileNetV2_SVM.pkl"
        )

        self.svm = self.artifacts["svm"]
        self.hog_scaler = self.artifacts["hog_scaler"]
        self.deep_scaler = self.artifacts["deep_scaler"]
        self.class_names = self.artifacts["class_names"]

        # Load trained MobileNetV2
        self.model = tf.keras.models.load_model(
            f"{models_dir}/MobileNetV2_NEU.keras"
        )

        # Extract Deep Features before Dropout and Dense
        self.feature_extractor = tf.keras.Model(
            inputs=self.model.input,
            outputs=self.model.layers[-3].output
        )

    def preprocess_image(self, image):

        # Convert image to RGB
        image = image.convert("RGB")

        # Resize image
        image = image.resize((224, 224))

        # Normalize to [-1, 1]
        image = np.array(image, dtype=np.float32)
        image = image / 127.5 - 1.0

        return image

    def extract_hog(self, image):

        # Convert from [-1, 1] to [0, 1]
        image = (image + 1.0) / 2.0
        image = np.clip(image, 0, 1)

        gray_image = rgb2gray(image)

        features = hog(
            gray_image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )

        return features.reshape(1, -1)

    def predict(self, image):

        image_array = self.preprocess_image(image)

        # Extract HOG Features
        hog_features = self.extract_hog(image_array)

        # Extract Deep Features
        deep_features = self.feature_extractor.predict(
            np.expand_dims(image_array, axis=0),
            verbose=0
        )

        # Apply saved scalers
        hog_scaled = self.hog_scaler.transform(hog_features)
        deep_scaled = self.deep_scaler.transform(deep_features)

        # Feature Fusion
        fusion_features = np.concatenate(
            [hog_scaled, deep_scaled],
            axis=1
        )

        # Hybrid prediction
        prediction = self.svm.predict(fusion_features)[0]

        return self.class_names[prediction]
