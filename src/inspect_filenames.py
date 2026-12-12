from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "raw" / "Original Data"

CATEGORIES = ["Frangipani", "Hibiscus", "Marigold", "Rose"]

print("\n========== IMAGE FILENAME INSPECTION ==========\n")

for category in CATEGORIES:

    category_path = DATASET_PATH / category

    images = [
        file for file in category_path.rglob("*")
        if file.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    print(f"\nCategory: {category}")
    print("Total Images:", len(images))

    print("\nFirst 15 filenames:")

    for image in images[:15]:
        print(image.name)

print("\n========== INSPECTION COMPLETED ==========")