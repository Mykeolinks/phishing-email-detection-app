import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/Phishing_Email.csv")
PROCESSED_PATH = Path("data/processed/phishing_emails_clean.csv")

MAX_TEXT_LENGTH = 10000

print("=" * 70)
print("DATASET CLEANING")
print("=" * 70)

print(f"Loading raw dataset from: {RAW_PATH}")
df = pd.read_csv(RAW_PATH)

print("\nOriginal shape:")
print(df.shape)

print("\nOriginal columns:")
print(df.columns.tolist())

# Keep only the useful columns
df = df[["Email Text", "Email Type"]].copy()

# Rename columns
df.rename(
    columns={
        "Email Text": "text",
        "Email Type": "label_name"
    },
    inplace=True
)

# Remove missing values
df.dropna(subset=["text", "label_name"], inplace=True)

# Convert to string and clean spaces
df["text"] = df["text"].astype(str).str.strip()
df["label_name"] = df["label_name"].astype(str).str.strip()

# Remove empty text rows
df = df[df["text"].str.len() > 0]

# Store original text length
df["original_length"] = df["text"].str.len()

# Remove duplicate email texts
before_duplicates = len(df)
df.drop_duplicates(subset=["text", "label_name"], inplace=True)
after_duplicates = len(df)

# Map labels
label_map = {
    "Safe Email": 0,
    "Phishing Email": 1
}

df["label"] = df["label_name"].map(label_map)

# Remove rows with unexpected labels
df.dropna(subset=["label"], inplace=True)
df["label"] = df["label"].astype(int)

# Truncate very long emails for laptop safety
df["was_truncated"] = df["original_length"] > MAX_TEXT_LENGTH
df["text"] = df["text"].str.slice(0, MAX_TEXT_LENGTH)

# Reorder columns
df = df[["text", "label", "label_name", "original_length", "was_truncated"]]

# Save cleaned dataset
PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(PROCESSED_PATH, index=False)

print("\nCleaning complete.")
print(f"Rows before duplicate removal: {before_duplicates}")
print(f"Rows after duplicate removal: {after_duplicates}")
print(f"Duplicates removed: {before_duplicates - after_duplicates}")

print("\nCleaned shape:")
print(df.shape)

print("\nCleaned label distribution:")
print(df["label_name"].value_counts())

print("\nBinary label distribution:")
print(df["label"].value_counts())

print("\nText length after cleaning:")
clean_lengths = df["text"].str.len()
print(f"Average length: {clean_lengths.mean():.2f}")
print(f"Minimum length: {clean_lengths.min()}")
print(f"Maximum length: {clean_lengths.max()}")

print("\nNumber of truncated emails:")
print(df["was_truncated"].value_counts())

print(f"\nCleaned dataset saved to: {PROCESSED_PATH}")
