# services/ml_service.py
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import io
import os

# ── Load model and labels ONCE at startup ──────────────
MODEL_PATH  = os.path.join("models", "disease_model.h5")
LABELS_PATH = os.path.join("models", "class_labels.json")

print("Loading disease detection model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH) as f:
    class_labels = json.load(f)

print(f"Model loaded. {len(class_labels)} diseases recognized.")


def predict_disease(image_bytes: bytes) -> dict:
    """
    Takes raw image bytes, returns disease name + confidence.
    ELI5: Like handing a leaf photo to a doctor and getting a diagnosis back.
    """
    # Open image from bytes (works with uploaded files directly)
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))

    # Normalize pixels from 0-255 to 0-1
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)   # model expects a "batch" of images

    # Run prediction
    predictions = model.predict(arr)[0]
    top_index   = int(np.argmax(predictions))
    confidence  = float(predictions[top_index]) * 100

    disease_raw = class_labels[str(top_index)]

    # Clean up the label — "Tomato___Early_blight" → readable format
    parts   = disease_raw.split("___")
    crop    = parts[0].replace("_", " ")
    disease = parts[1].replace("_", " ") if len(parts) > 1 else "Healthy"

    # Build treatment suggestion (you can expand this dictionary)
    treatments = {
        "Early blight"  : "Apply copper-based fungicide. Remove infected leaves.",
        "Late blight"   : "Use Mancozeb spray. Avoid overhead watering.",
        "Leaf curl"     : "Control whiteflies. Use neem oil spray.",
        "Healthy"       : "Your crop looks healthy! No action needed.",
    }
    treatment = treatments.get(disease, "Consult your local agriculture officer.")

    return {
        "crop"       : crop,
        "disease"    : disease,
        "confidence" : round(confidence, 1),
        "treatment"  : treatment,
        "is_healthy" : disease == "Healthy"
    }