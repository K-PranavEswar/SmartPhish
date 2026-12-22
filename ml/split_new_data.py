from pathlib import Path
import pandas as pd
import sys
from urllib.parse import urlparse
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DATA_PATH = BASE_DIR / "data" / "processed" / "url_only_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

def get_domain(url):
    url = str(url).strip()
    if "://" not in url:
        url = "https://" + url
    return (urlparse(url).hostname or "").lower()

def main():
    print("Loading URL-only dataset...")
    df = pd.read_csv(DATA_PATH)

    required_columns = ["URL", "label"]
    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    df["Domain"] = df["URL"].apply(get_domain)

    df = df[df["Domain"] != ""].copy()

    if df["Domain"].nunique() < 3:
        raise ValueError("Not enough unique domains for splitting.")

    print(f"Total records: {len(df)}")
    print(f"Unique hostnames: {df['Domain'].nunique()}")

    print("\nCreating training and testing split...")

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=42
    )

    train_val_indices, test_indices = next(
        first_split.split(df, groups=df["Domain"])
    )

    train_val = df.iloc[train_val_indices].copy()
    test_data = df.iloc[test_indices].copy()

    print("Creating training and validation split...")

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.17647,
        random_state=42
    )

    train_indices, validation_indices = next(
        second_split.split(train_val, groups=train_val["Domain"])
    )

    train_data = train_val.iloc[train_indices].copy()
    validation_data = train_val.iloc[validation_indices].copy()

    splits = {
        "new_train_data.csv": train_data,
        "new_validation_data.csv": validation_data,
        "new_test_data.csv": test_data
    }

    for filename, data in splits.items():
        data.to_csv(OUTPUT_DIR / filename, index=False)

    train_domains = set(train_data["Domain"])
    validation_domains = set(validation_data["Domain"])
    test_domains = set(test_data["Domain"])

    print("\nDOMAIN OVERLAP CHECK")
    print("-" * 40)
    print("Train vs Validation:", len(train_domains & validation_domains))
    print("Train vs Test:", len(train_domains & test_domains))
    print("Validation vs Test:", len(validation_domains & test_domains))

    print("\nSPLIT SUMMARY")
    print("-" * 40)

    for name, data in splits.items():
        print(f"\n{name}")
        print(f"Records: {len(data)}")
        print(f"Unique hostnames: {data['Domain'].nunique()}")
        print("Labels:")
        print(data["label"].value_counts().sort_index())

    print("\nAll split files saved successfully.")

if __name__ == "__main__":
    main()
