# train.py — KisanCare Disease Detection Model
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import json
import os

# ── CONFIG ──────────────────────────────────────────────
DATA_DIR = "../data/train"         # path to your dataset
VAL_DIR = "../data/valid"         # path to your validation dataset
IMG_SIZE    = (224, 224)               # MobileNetV2 expects 224x224
BATCH_SIZE  = 32                       # how many images to process at once
EPOCHS      = 10                       # how many times to study the full dataset
MODEL_PATH  = "disease_model.h5"       # where to save the trained model
LABELS_PATH = "class_labels.json"      # saves the disease name list

# ── STEP 1: DATA LOADING + AUGMENTATION ─────────────────
# Training datagen (with augmentation)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)

# Validation datagen (ONLY rescaling, no "fake" variations needed for testing)
val_datagen = ImageDataGenerator(rescale=1./255)

# Load from the physical 'train' folder
train_data = train_datagen.flow_from_directory(
    "../data/train",           # Points to your 38 folders in train
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Load from the physical 'valid' folder
val_data = val_datagen.flow_from_directory(
    "../data/valid",           # Points to your 38 folders in valid
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Save class names (e.g. "Tomato_Early_blight") to a file
class_labels = {v: k for k, v in train_data.class_indices.items()}
with open(LABELS_PATH, 'w') as f:
    json.dump(class_labels, f)

print(f"Found {train_data.num_classes} disease classes")
print(f"Training images: {train_data.samples}")
print(f"Validation images: {val_data.samples}")

# ── STEP 2: BUILD THE MODEL ──────────────────────────────
# Load MobileNetV2 pre-trained on ImageNet
# include_top=False means we remove its original classifier
# and add our own for plant diseases
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze the base model — don't change its existing knowledge
# We only train the new layers we add on top
base_model.trainable = False

# Build the full model
model = models.Sequential([
    base_model,                                      # pre-trained vision
    layers.GlobalAveragePooling2D(),                 # compress features
    layers.Dense(128, activation='relu'),            # learn disease patterns
    layers.Dropout(0.3),                             # prevent overfitting
    layers.Dense(train_data.num_classes,             # one output per disease
                 activation='softmax')               # gives % confidence
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ── STEP 3: TRAIN ───────────────────────────────────────
print("\nStarting training... this may take 20–60 minutes")

history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data,
    callbacks=[
        # Stop early if accuracy stops improving
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=3,
            restore_best_weights=True
        ),
        # Save the best model automatically
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
)

print("Training complete!")

# ── STEP 4: VISUALIZE TRAINING ───────────────────────────
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'],     label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'],     label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('training_results.png')
plt.show()
print("Graph saved as training_results.png")

# ── STEP 5: CONVERT TO TFLITE ────────────────────────────
print("Converting to TFLite for mobile...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # makes it smaller
tflite_model = converter.convert()

with open('disease_model.tflite', 'wb') as f:
    f.write(tflite_model)

h5_size    = os.path.getsize(MODEL_PATH) / (1024*1024)
tflite_size = os.path.getsize('disease_model.tflite') / (1024*1024)
print(f"Original model: {h5_size:.1f} MB")
print(f"TFLite model:   {tflite_size:.1f} MB")
print("Done! Files saved: disease_model.tflite, class_labels.json")

