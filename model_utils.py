import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model as tf_load_model  # Rename to avoid conflict
from tensorflow.keras.preprocessing import image
#from PIL import Image  # Add this line


CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

def load_model():
    model = tf_load_model("fine_tuned_model.h5")
    #for layer in model.layers:
        #print(layer.name)
    return model

def preprocess_image(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict(model, img_array):
    preds = model.predict(img_array)[0] 
    
    if preds.shape[0] != len(CLASS_NAMES):
        raise ValueError(f"Expected {len(CLASS_NAMES)} class probabilities, but got {preds.shape}")

    pred_class = np.argmax(preds)  # Most confident class index
    confidence = preds[pred_class]  # Confidence of the predicted class
    uncertainty = np.std(preds)  # Measure of uncertainty

    print(f"Predictions: {preds}")
    print(f"Predicted class: {CLASS_NAMES[pred_class]}, Confidence: {confidence:.4f}, Uncertainty: {uncertainty:.4f}")

    return pred_class, confidence, uncertainty, preds

