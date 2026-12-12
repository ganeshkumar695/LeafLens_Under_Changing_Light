import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "processed"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Confirmed same-leaf image pairs
same_leaf_pairs = [
    ("Frangipani", "Frangipani (43).jpg", "Frangipani (44).jpg"),
    ("Frangipani", "Frangipani (45).jpg", "Frangipani (46).jpg"),
    ("Marigold", "Marigold (126).jpg", "Marigold (147).jpg"),
    ("Rose", "Rose (11).jpg", "Rose (12).jpg"),
    ("Rose", "Rose (15).jpg", "Rose (16).jpg"),
    ("Rose", "Rose (18).jpg", "Rose (19).jpg"),
    ("Rose", "Rose (24).jpg", "Rose (25).jpg"),
    ("Rose", "Rose (31).jpg", "Rose (32).jpg"),
    ("Rose", "Rose (33).jpg", "Rose (34).jpg"),
    ("Rose", "Rose (7).jpg", "Rose (8).jpg"),
]

# Create image-to-group mapping
group_mapping = {}

for category, image1, image2 in same_leaf_pairs:
    group_id = f"{category}_PAIR_{image1}_{image2}"

    group_mapping[image1] = group_id
    group_mapping[image2] = group_id

all_results = []

categories = ["Frangipani", "Hibiscus", "Marigold", "Rose"]

for category in categories:

    category_path = DATASET_DIR / category

    images = sorted([
        file for file in category_path.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if not images:
        print(f"No images found in {category}")
        continue

    image_names = [image.name for image in images]

    # Assign groups
    groups = []

    for image in images:
        if image.name in group_mapping:
            groups.append(group_mapping[image.name])
        else:
            groups.append(f"{category}_SINGLE_{image.name}")

    # First split: 70% train, 30% remaining
    splitter1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42
    )

    train_idx, remaining_idx = next(
        splitter1.split(image_names, groups=groups)
    )

    # Second split: remaining data into validation and test
    remaining_names = [image_names[i] for i in remaining_idx]
    remaining_groups = [groups[i] for i in remaining_idx]

    splitter2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42
    )

    val_idx, test_idx = next(
        splitter2.split(remaining_names, groups=remaining_groups)
    )

    split_assignments = {}

    for i in train_idx:
        split_assignments[i] = "train"

    for i in remaining_idx[val_idx]:
        split_assignments[i] = "validation"

    for i in remaining_idx[test_idx]:
        split_assignments[i] = "test"

    for i, image in enumerate(images):
        all_results.append({
            "image_name": image.name,
            "label": category,
            "image_path": str(image.relative_to(BASE_DIR)),
            "group_id": groups[i],
            "split": split_assignments[i]
        })

    print(f"\nCategory: {category}")
    print(f"Total Images: {len(images)}")
    print(f"Training: {sum(1 for i in train_idx)}")
    print(f"Validation: {len(val_idx)}")
    print(f"Testing: {len(test_idx)}")

# Save split information
df = pd.DataFrame(all_results)

output_path = RESULTS_DIR / "dataset_split.csv"
df.to_csv(output_path, index=False)

print("\n========== FINAL DATASET SPLIT ==========")
print(df.groupby(["label", "split"]).size())
print("\nTotal Images:", len(df))
print("Split file saved:", output_path)
print("\nDataset splitting completed!")