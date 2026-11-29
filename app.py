
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Page configuration
st.set_page_config(
    page_title="Diabetic Retinopathy Classification",
    page_icon="👁️",
    layout="centered"
)

# Class labels
class_names = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

# Model path
model_path = "/content/drive/MyDrive/Diabetic_Retinopathy_Project/best_dr_model.keras"

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(model_path)

model = load_model()

# Application heading
st.title("Diabetic Retinopathy Severity Classification")
st.write("AI/ML Based Retinal Image Classification")

st.divider()

# Upload retinal image
uploaded_file = st.file_uploader(
    "Upload a Retinal Fundus Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Retinal Image", width=350)

    if st.button("Predict Severity"):

        # Image preprocessing
        img = image.resize((224, 224))
        img_array = np.array(img, dtype=np.float32)

        img_array = preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)

        # Prediction
        predictions = model.predict(img_array)

        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0]) * 100

        # Display result
        st.subheader("Prediction Result")
        st.success(f"Predicted Class: {class_names[predicted_class]}")

        st.write(f"Model confidence score: {confidence:.2f}%")

        st.write("Class-wise prediction scores:")

        for i, name in enumerate(class_names):
            st.write(f"{name}: {predictions[0][i] * 100:.2f}%")

st.divider()

st.warning(
    "Educational prototype only. This model is not validated "
    "for clinical use and must not be used for medical diagnosis."
)

st.caption("MCA AI/ML Project | Diabetic Retinopathy Classification")
