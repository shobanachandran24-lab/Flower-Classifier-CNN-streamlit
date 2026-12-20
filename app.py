import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

import json
import os

# Class order is saved by train_model.py; fallback is the sorted default order.
if os.path.exists("class_names.json"):
    with open("class_names.json") as f:
        CLASS_NAMES = json.load(f)
else:
    CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
IMG_SIZE = 150  # same as the notebook: load_img(..., target_size=(150, 150))


# Load the saved model once (not on every interaction)
@st.cache_resource
def load_cnn_model():
    return load_model("flower_cnn_model.keras")


model = load_cnn_model()

# App title
st.title("🌸 Flower Classifier")
st.write(
    "Upload a flower image and the CNN model will predict whether it is a "
    "daisy, dandelion, rose, sunflower or tulip."
)

# User input
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert to RGB so PNGs with transparency / grayscale images also work
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Preprocess: same steps as the notebook (150x150x3, pixel values / 255)
    img_resized = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img_resized) / 255.0
    img_array = img_array.reshape(1, IMG_SIZE, IMG_SIZE, 3)  # batch of 1 image

    # Prediction (softmax output: one probability per class)
    prediction = model.predict(img_array)[0]
    best = int(np.argmax(prediction))
    confidence = float(prediction[best])

    # Output
    st.subheader("Prediction Result")
    st.write(f"🌼 **{CLASS_NAMES[best].capitalize()}**")

    st.subheader("Prediction Probability")
    st.write(f"Confidence: {confidence:.2%}")
    st.progress(confidence)

    # Probability for every class
    st.subheader("All Class Probabilities")
    st.bar_chart({name: float(p) for name, p in zip(CLASS_NAMES, prediction)})
