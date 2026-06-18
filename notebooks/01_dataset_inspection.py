import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/Phishing_Email.csv")

print("=" * 60)
print("DATASET INSPECTION")
print("=" * 60)

print(f"Dataset path: {DATA_PATH}")
print(f"File exists: {DATA_PATH.exists()}")

if DATA_PATH.exists():
    file_size_mb = DATA_PATH.stat().st_size / (1024 * 1024)
    print(f"File size: {file_size_mb:.2f} MB")

print("\nLoading dataset...")
df = pd.read_csv(DATA_PATH)

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nLabel/value counts for each column:")
for col in df.columns:
    print(f"\nColumn: {col}")
    print(df[col].value_counts(dropna=False).head(10))

print("\nText length check:")

possible_text_columns = [
    col for col in df.columns
    if "text" in col.lower() or "email" in col.lower() or "body" in col.lower()
]

for col in possible_text_columns:
    try:
        lengths = df[col].astype(str).str.len()
        print(f"\nColumn: {col}")
        print(f"Average length: {lengths.mean():.2f}")
        print(f"Minimum length: {lengths.min()}")
        print(f"Maximum length: {lengths.max()}")
    except Exception as e:
        print(f"Could not check text length for {col}: {e}")

print("\nInspection complete.")
