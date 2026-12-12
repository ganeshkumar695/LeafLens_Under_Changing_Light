import os
import hashlib
import pandas as pd
from pathlib import Path
from PIL import Image, UnidentifiedImageError

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "raw" / "Original Data"
RESULT_PATH = BASE_DIR / "results"
RESULT_PATH.mkdir(parents=True, exist_ok=True)
# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
# Categories
CATEGORIES = [
    "Frangipani",
    "Hibiscus",
    "Marigold",
    "Rose"
]
manifest = []
duplicate_images = []
corrupted_images = []

hash_records = {}
print("\n========== LEAFLENS DATASET VERIFICATION ==========\n")
total_images = 0
for category in CATEGORIES:
    category_path = DATASET_PATH / category
    if not category_path.exists():
        print(f"WARNING: {category} folder not found!")
        continue
    images = [
        file for file in category_path.rglob("*")
        if file.suffix.lower() in IMAGE_EXTENSIONS
    ]
    print(f"\nCategory: {category}")
    print(f"Total Images: {len(images)}")
    total_images += len(images)
    for image_path in images:
        try:
            # Read image
            with Image.open(image_path) as img:
                img.verify()
            # Reopen to read dimensions
            with Image.open(image_path) as img:

                width, height = img.size
                image_format = img.format

            # Generate image hash
            with open(image_path, "rb") as f:
                image_hash = hashlib.sha256(f.read()).hexdigest()

            # Duplicate detection
            if image_hash in hash_records:
                duplicate_images.append({
                    "image": str(image_path),
                    "duplicate_of": hash_records[image_hash]
                })
            else:
                hash_records[image_hash] = str(image_path)
            # Manifest entry
            manifest.append({
                "image_id": image_path.name,
                "plant_species": category,
                "label": category,
                "file_path": str(image_path),
                "image_format": image_format,
                "width": width,
                "height": height,
                "capture_device": "",
                "location_group": "",
                "lighting_group": "",
                "annotator": "",
                "license": "CC BY 4.0"
            })
        except (UnidentifiedImageError, OSError, ValueError) as error:
            corrupted_images.append({
                "image": str(image_path),
                "error": str(error)
            })
# Create manifest
manifest_df = pd.DataFrame(manifest)

manifest_file = RESULT_PATH / "image_manifest.csv"

manifest_df.to_csv(manifest_file, index=False)
# Save duplicate report
pd.DataFrame(duplicate_images).to_csv(
    RESULT_PATH / "duplicate_report.csv",
    index=False
)
# Save corrupted image report
pd.DataFrame(corrupted_images).to_csv(
    RESULT_PATH / "corrupted_images.csv",
    index=False
)
# Final summary
print("\n========== FINAL SUMMARY ==========")
print("Total Images:", total_images)
print("Valid Images:", len(manifest))
print("Duplicate Images:", len(duplicate_images))
print("Corrupted Images:", len(corrupted_images))
print("\nImage Manifest Saved:", manifest_file)
print("\nDataset Verification Completed!")