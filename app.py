import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

# Load your trained model
model = tf.keras.models.load_model('plant_cnn_model.h5')

# App title
st.title("Rice Plant Disease Prediction")

# Upload image
uploaded_file = st.file_uploader("Upload a rice leaf image", type=['jpg','jpeg','png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)

    # Preprocess image (resize etc. depending on your model)
    img_array = np.array(image.resize((224,224)))/255.0  # Example: 224x224 model input
    img_array = np.expand_dims(img_array, axis=0)

    # Predict button
    if st.button("Predict"):
        prediction = model.predict(img_array)
        class_idx = np.argmax(prediction)
        confidence = np.max(prediction)

        # Map class index to disease name
        classes = ['Bacterial leaf blight', 'Brown spot', 'Leaf smut', 'Healthy']  # example
        st.success(f"Disease: {classes[class_idx]}")
        st.info(f"Confidence: {confidence*100:.2f}%")
