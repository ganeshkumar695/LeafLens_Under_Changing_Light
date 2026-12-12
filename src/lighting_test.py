import tensorflow as tf
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import accuracy_score

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Load model
model = tf.keras.models.load_model(
    BASE_DIR / "models" / "leaflens_model.keras"
)

# Load class names
with open(BASE_DIR / "models" / "class_names.json") as f:
    class_names = json.load(f)

# Load test images
df = pd.read_csv(BASE_DIR / "results" / "dataset_split.csv")
test_df = df[df["split"] == "test"].copy()

paths = [
    str(BASE_DIR / path) for path in test_df["image_path"]
]

actual_labels = test_df["label"].tolist()

# Load images
def load_image(path):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (224, 224))
    return image / 255.0

dataset = tf.data.Dataset.from_tensor_slices(paths)

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

images = list(dataset.as_numpy_iterator())
images = np.array(images)

# Lighting conditions
conditions = {
    "Normal Lighting": 0,
    "Low Lighting": -0.3,
    "Bright Lighting": 0.3
}

results = []

for condition, adjustment in conditions.items():

    test_images = np.clip(
        images + adjustment, 0, 1
    )

    predictions = model.predict(
        test_images,
        batch_size=32,
        verbose=0
    )

    predicted_labels = [
        class_names[i]
        for i in np.argmax(predictions, axis=1)
    ]

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    results.append({
        "Lighting Condition": condition,
        "Accuracy": round(accuracy * 100, 2)
    })

# Display results
result_df = pd.DataFrame(results)

print("\n========== LIGHTING TEST RESULTS ==========")
print(result_df.to_string(index=False))

# Save results
result_df.to_csv(
    BASE_DIR / "results" / "lighting_test_results.csv",
    index=False
)

print("\nLighting test results saved successfully!")