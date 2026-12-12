import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "dataset" / "Metadata CSV Fields of the FHMR Leaf Image Dataset.csv"
df = pd.read_csv(CSV_PATH)

print("\n========== METADATA INSPECTION ==========")
print("\nTotal Rows:", len(df))
print("\nColumn Names:")
print(df.columns.tolist())
print("\nFirst 5 Records:")
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())
print("\n========== INSPECTION COMPLETED ==========")