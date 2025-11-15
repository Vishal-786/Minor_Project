import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------------------------------------------------
# Load Model
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_model.h5")

model = load_model()

# ---------------------------------------------------------
# Page Setup
# ---------------------------------------------------------
st.set_page_config(page_title="Pneumonia Detector", page_icon="🩺", layout="wide")

st.title("🩺 Pneumonia Detection from Chest X-ray")
st.write("Upload a chest X-ray image and the model will predict **Normal** or **Pneumonia**.")

st.markdown("---")

# ---------------------------------------------------------
# Upload Image
# ---------------------------------------------------------
uploaded_file = st.file_uploader("📤 Upload Chest X-ray", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    # Load Image
    img = Image.open(uploaded_file).convert("RGB")
    img_resized = img.resize((224, 224))

    st.subheader("📌 Uploaded Image")
    st.image(img_resized, caption="Chest X-ray", use_container_width=True)

    # Preprocess
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)   # (1,224,224,3)

    # Prediction
    prediction = model.predict(img_array)
    prob = float(prediction[0][0])

    # Class Decision
    if prob > 0.5:
        final_class = "PNEUMONIA"
        message = "⚠ The lungs show signs that may indicate pneumonia. Please consult a doctor for confirmation."
    else:
        final_class = "NORMAL"
        message = "✅ The lungs appear normal. No strong signs of pneumonia detected."

    # Results
    st.markdown("---")
    st.header(f"🩺 Prediction: **{final_class}**")

    st.subheader("📊 Confidence Score")
    st.write(f"**Pneumonia Probability:** {prob * 100:.2f}%")
    st.write(f"**Normal Probability:** {(1 - prob) * 100:.2f}%")
    st.progress(prob)

    st.markdown("### 📝 Model Interpretation")
    st.info(message)

else:
    st.info("⬆️ Please upload a chest X-ray image to start prediction.")
