import cv2
import pandas as pd
from pathlib import Path
from PIL import Image
import imagehash

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "raw" / "Original Data"
RESULTS_PATH = BASE_DIR / "results"

RESULTS_PATH.mkdir(exist_ok=True)

CATEGORIES = ["Frangipani", "Hibiscus", "Marigold", "Rose"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

HASH_THRESHOLD = 5

print("\n========== NEAR DUPLICATE DETECTION ==========\n")

all_hashes = []

for category in CATEGORIES:

    category_path = DATASET_PATH / category

    for image_path in category_path.rglob("*"):

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:
            img_hash = imagehash.phash(Image.open(image_path))

            all_hashes.append({
                "category": category,
                "image_name": image_path.name,
                "image_path": str(image_path),
                "hash": img_hash
            })

        except Exception as error:
            print("Error:", image_path.name, error)


duplicates = []

for i in range(len(all_hashes)):

    for j in range(i + 1, len(all_hashes)):

        hash_distance = (
            all_hashes[i]["hash"] - all_hashes[j]["hash"]
        )

        if hash_distance <= HASH_THRESHOLD:

            duplicates.append({
                "image_1": all_hashes[i]["image_name"],
                "category_1": all_hashes[i]["category"],
                "image_2": all_hashes[j]["image_name"],
                "category_2": all_hashes[j]["category"],
                "hash_distance": hash_distance
            })


duplicate_df = pd.DataFrame(duplicates)

output_file = RESULTS_PATH / "near_duplicate_report.csv"

duplicate_df.to_csv(output_file, index=False)

print("Total Images Checked:", len(all_hashes))
print("Similar Image Pairs Found:", len(duplicate_df))
print("Hash Distance Threshold:", HASH_THRESHOLD)

print("\nReport Saved:", output_file)

print("\nNear Duplicate Detection Completed!")