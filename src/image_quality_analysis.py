import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "raw" / "Original Data"
RESULTS_PATH = BASE_DIR / "results"

RESULTS_PATH.mkdir(exist_ok=True)

CATEGORIES = [
    "Frangipani",
    "Hibiscus",
    "Marigold",
    "Rose"
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

results = []

print("\n========== IMAGE QUALITY ANALYSIS ==========\n")

for category in CATEGORIES:
    category_path = DATASET_PATH / category
    for image_path in category_path.rglob("*"):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        # Image dimensions
        height, width = image.shape[:2]

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Blur detection using Laplacian variance
        blur_score = cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()

        # Brightness calculation
        brightness = np.mean(gray)

        # Image quality classification
        if blur_score < 100:
            blur_status = "Possibly Blurry"
        else:
            blur_status = "Sharp"

        if brightness < 70:
            lighting_status = "Dark"
        elif brightness > 190:
            lighting_status = "Bright"
        else:
            lighting_status = "Normal"

        results.append({
            "image_name": image_path.name,
            "category": category,
            "width": width,
            "height": height,
            "blur_score": round(blur_score, 2),
            "blur_status": blur_status,
            "brightness": round(brightness, 2),
            "lighting_status": lighting_status
        })
# Create DataFrame
df = pd.DataFrame(results)

# Save analysis
output_file = RESULTS_PATH / "image_quality_report.csv"
df.to_csv(output_file, index=False)

# Summary
print("Total Images Analysed:", len(df))
print("\nBlur Analysis:")
print(df["blur_status"].value_counts())
print("\nLighting Analysis:")
print(df["lighting_status"].value_counts())
print("\nCategory Distribution:")
print(df["category"].value_counts())
print("\nImage Dimensions:")
print(df[["width", "height"]].describe())

# Visualization 1: Category distribution
plt.figure(figsize=(8, 5))

df["category"].value_counts().plot(kind="bar")

plt.title("Leaf Image Distribution")
plt.xlabel("Category")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(
    RESULTS_PATH / "category_distribution.png"
)
plt.show()

# Visualization 2: Blur distribution
plt.figure(figsize=(8, 5))

df["blur_score"].hist(bins=30)

plt.title("Image Blur Score Distribution")
plt.xlabel("Laplacian Variance")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(
    RESULTS_PATH / "blur_distribution.png"
)
plt.show()

# Visualization 3: Brightness distribution
plt.figure(figsize=(8, 5))
df["brightness"].hist(bins=30)
plt.title("Image Brightness Distribution")
plt.xlabel("Brightness")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(
    RESULTS_PATH / "brightness_distribution.png"
)
plt.show()
print("\nQuality Analysis Completed Successfully!")
print("Reports saved in:", RESULTS_PATH)