import cv2
import numpy as np
from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "dataset" / "raw" / "Original Data"
OUTPUT_PATH = BASE_DIR / "dataset" / "processed"
CATEGORIES = ["Frangipani", "Hibiscus", "Marigold", "Rose"]
IMAGE_SIZE = (224, 224)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
processed_data = []

print("\n========== IMAGE PREPROCESSING ==========\n")
for category in CATEGORIES:
    category_input = INPUT_PATH / category
    category_output = OUTPUT_PATH / category
    category_output.mkdir(parents=True, exist_ok=True)
    count = 0

    for image_path in category_input.rglob("*"):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        # Resize image
        resized_image = cv2.resize(image, IMAGE_SIZE)

        # Normalize pixel values (0 to 1)
        normalized_image = resized_image.astype(np.float32) / 255.0

        # Convert normalized values back to 8-bit for saving
        save_image = (normalized_image * 255).astype(np.uint8)

        # Save processed image
        output_file = category_output / image_path.name
        cv2.imwrite(str(output_file), save_image)

        processed_data.append({
            "image_name": image_path.name,
            "category": category,
            "width": IMAGE_SIZE[0],
            "height": IMAGE_SIZE[1],
            "status": "Processed"
        })
        count += 1
    print(f"{category}: {count} images processed")

# Save processing report
df = pd.DataFrame(processed_data)
report_path = BASE_DIR / "results" / "preprocessing_report.csv"
df.to_csv(report_path, index=False)

print("\n========== FINAL SUMMARY ==========")
print("Total Images Processed:", len(df))
print("Image Size:", IMAGE_SIZE)
print("Preprocessing Report:", report_path)
print("\nImage Preprocessing Completed Successfully!")