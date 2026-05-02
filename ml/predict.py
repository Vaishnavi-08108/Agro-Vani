# predict.py — test your model on a new leaf photo
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# Load the model and labels
model      = tf.keras.models.load_model('disease_model.h5')
with open('class_labels.json') as f:
    labels = json.load(f)

def predict_disease(image_path):
    img = Image.open(image_path).resize((224, 224))
    arr = np.array(img) / 255.0          # normalize
    arr = np.expand_dims(arr, axis=0)    # add batch dimension

    predictions = model.predict(arr)[0]
    top_index   = np.argmax(predictions)
    confidence  = predictions[top_index] * 100

    disease = labels[str(top_index)]
    print(f"Disease detected : {disease}")
    print(f"Confidence       : {confidence:.1f}%")
    return disease, confidence

# Test with any leaf image
predict_disease("test_leaf.jpeg")