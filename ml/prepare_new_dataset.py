from pathlib import Path
import sys
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from features.url_feature_extractor import extract_url_features

INPUT_PATH = BASE_DIR / "data" / "raw" / "FakeURL_Dataset.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "url_only_dataset.csv"

def main():
    print("Loading original dataset...")
    df = pd.read_csv(INPUT_PATH)

    if "URL" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset must contain URL and label columns.")

    records = []
    failed = []

    print("Extracting URL-only features...")

    for index, row in df.iterrows():
        try:
            url = str(row["URL"]).strip()

            if not url or url.lower() == "nan":
                raise ValueError("Empty URL")

            features = extract_url_features(url)
            features["URL"] = url
            features["label"] = int(row["label"])
            records.append(features)

        except Exception as error:
            failed.append({
                "row": index,
                "url": str(row.get("URL", "")),
                "error": str(error)
            })

        if (index + 1) % 25000 == 0:
            print(f"Processed {index + 1}/{len(df)} records")

    result = pd.DataFrame(records)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("\nDATASET PREPARATION COMPLETED")
    print("-" * 40)
    print(f"Original records: {len(df)}")
    print(f"Successful records: {len(result)}")
    print(f"Failed records: {len(failed)}")
    print(f"Total columns: {len(result.columns)}")
    print(f"Extracted features: {len(result.columns) - 2}")
    print(f"Saved to: {OUTPUT_PATH}")

    print("\nLabel distribution:")
    print(result["label"].value_counts().sort_index())

    if failed:
        failed_path = OUTPUT_PATH.parent / "failed_url_records.csv"
        pd.DataFrame(failed).to_csv(failed_path, index=False)
        print(f"\nFailed records saved to: {failed_path}")

    print("\nDataset columns:")
    print(result.columns.tolist())

if __name__ == "__main__":
    main()
