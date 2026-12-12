import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "results" / "test_predictions.csv"
RESULTS_DIR = BASE_DIR / "results"

# Load test predictions
df = pd.read_csv(CSV_PATH)

actual = df["label"]
predicted = df["predicted_label"]
class_names = sorted(actual.unique())

# Calculate accuracy
accuracy = accuracy_score(actual, predicted)

print("========== MODEL PERFORMANCE ==========")
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(actual, predicted))

# Confusion matrix
cm = confusion_matrix(
    actual,
    predicted,
    labels=class_names
)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title("LeafLens - Confusion Matrix")
plt.xlabel("Predicted Flower")
plt.ylabel("Actual Flower")
plt.tight_layout()

plt.savefig(RESULTS_DIR / "confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved successfully!")