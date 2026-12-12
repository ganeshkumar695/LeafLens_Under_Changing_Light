import tensorflow as tf
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Load model
model = tf.keras.models.load_model(
    BASE_DIR / "models" / "leaflens_model.keras"
)

# Load class names
with open(BASE_DIR / "models" / "class_names.json") as f:
    class_names = json.load(f)

# Load test data
df = pd.read_csv(BASE_DIR / "results" / "dataset_split.csv")
test_df = df[df["split"] == "test"].copy()

print("Total Test Images:", len(test_df))

# Image paths and labels
image_paths = [
    str(BASE_DIR / path) for path in test_df["image_path"]
]

actual_labels = test_df["label"].tolist()

# Load images in batches
def load_image(path):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (224, 224))
    return image / 255.0

dataset = tf.data.Dataset.from_tensor_slices(image_paths)

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(32).prefetch(tf.data.AUTOTUNE)

# Predict all images together
predictions = model.predict(dataset, verbose=1)

predicted_labels = [
    class_names[i] for i in np.argmax(predictions, axis=1)
]

# Calculate accuracy
accuracy = accuracy_score(actual_labels, predicted_labels)

print("\n========== MODEL TESTING RESULTS ==========")
print("Total Test Images:", len(test_df))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    actual_labels,
    predicted_labels,
    labels=class_names,
    zero_division=0
))

print("\n========== CONFUSION MATRIX ==========")

print(confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=class_names
))

# Save results
test_df["predicted_label"] = predicted_labels

test_df.to_csv(
    BASE_DIR / "results" / "test_predictions.csv",
    index=False
)

print("\nTest predictions saved successfully!")