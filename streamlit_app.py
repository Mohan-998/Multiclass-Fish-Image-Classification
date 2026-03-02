
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
import os
import sys

# Add current directory to path so imports work
if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())

from data_loader import get_class_names

st.set_page_config(page_title="Fish Classifier", page_icon="🐟")

import glob
import json
from tensorflow.keras.applications import mobilenet, vgg16, resnet50, inception_v3

@st.cache_resource
def load_and_prep_model():
    model_path = 'best_fish_model.h5'
    if not os.path.exists(model_path):
        return None
        
    # Determine which model is best to set custom objects
    json_files = glob.glob(os.path.join('results', '*_metrics.json'))
    best_model_name = None
    best_acc = -1.0
    
    for f in json_files:
        try:
            with open(f, 'r') as file:
                data = json.load(file)
                if data.get('val_accuracy', -1) > best_acc:
                    best_acc = data['val_accuracy']
                    best_model_name = data.get('model')
        except:
            continue
            
    custom_objects = {}
    if best_model_name == 'MobileNet':
        custom_objects['preprocess_input'] = mobilenet.preprocess_input
    elif best_model_name == 'VGG16':
        custom_objects['preprocess_input'] = vgg16.preprocess_input
    elif best_model_name == 'ResNet50':
        custom_objects['preprocess_input'] = resnet50.preprocess_input
    elif best_model_name == 'InceptionV3':
        custom_objects['preprocess_input'] = inception_v3.preprocess_input

    try:
        model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def predict_image(image_data, model):
    size = (224, 224)    
    image = ImageOps.fit(image_data, size, Image.LANCZOS)
    img_array = np.asarray(image)
    
    # Ensure 3 channels (RGB)
    if img_array.shape[-1] != 3:
         # Handle alpha channel or grayscale
         st.warning("Image has unexpected channels. Converting to RGB.")
         image = image.convert('RGB')
         img_array = np.asarray(image)

    # Expand dims to create batch: (1, 224, 224, 3)
    img_reshape = np.expand_dims(img_array, axis=0)
    
    # Predict
    # The models handle preprocessing (rescaling, etc.) internally as defined in model_factory
    predictions = model.predict(img_reshape)
    return predictions[0]

# Load resources
class_names = get_class_names()
model = load_and_prep_model()

# UI
st.title("🐟 Multiclass Fish Image Classification")
st.markdown("Upload an image of a fish to identify its species.")

file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if file is not None:
    image = Image.open(file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    if st.button("Classify"):
        if model is None:
            st.error("Model not found! Please ensure 'best_fish_model.h5' exists.")
        else:
            with st.spinner('Analyzing...'):
                predictions = predict_image(image, model)
                class_idx = np.argmax(predictions)
                confidence = np.max(predictions) * 100
                
                label = class_names[class_idx] if class_idx < len(class_names) else f"Class {class_idx}"
                
                st.success(f"Prediction: **{label}**")
                st.info(f"Confidence: **{confidence:.2f}%**")
                
                # Show probabilities
                st.bar_chart(predictions)
