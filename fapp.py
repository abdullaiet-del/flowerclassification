import streamlit as st
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("model/flower_model.keras")
class_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

st.title("Flower Classifier 🌸")

uploaded_file = st.file_uploader("Upload an image")

if uploaded_file:
    img = tf.keras.utils.load_img(uploaded_file, target_size=(180, 180))
    st.image(uploaded_file)

    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions)

    st.write("Prediction:", class_names[np.argmax(score)])