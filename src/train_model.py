import tensorflow as tf
import pandas as pd
import numpy as np
import json
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "results" / "dataset_split.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Read dataset split
df = pd.read_csv(CSV_PATH)

# Separate training and validation data
train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()

# Class names
class_names = sorted(df["label"].unique())
class_map = {name: i for i, name in enumerate(class_names)}
print("Classes:", class_names)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))

# Load images
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (224, 224))
    image = image / 255.0

    return image, label

# Prepare dataset
def prepare_dataset(dataframe, shuffle=False):
    paths = [
        str(BASE_DIR / path)
        for path in dataframe["image_path"]
    ]

    labels = [
        class_map[label]
        for label in dataframe["label"]
    ]

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )
    # Shuffle training data
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=42
        )
    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )
    dataset = dataset.batch(32).prefetch(tf.data.AUTOTUNE)

    return dataset

train_data = prepare_dataset(train_df, shuffle=True)
val_data = prepare_dataset(val_df)

# Create CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(4, activation="softmax")
])
# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
# Train model
model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)
# Save model
model.save(MODEL_DIR / "leaflens_model.keras")

# Save class names
with open(MODEL_DIR / "class_names.json", "w") as file:
    json.dump(class_names, file)

print("\nModel training completed!")
print("Model saved successfully!")