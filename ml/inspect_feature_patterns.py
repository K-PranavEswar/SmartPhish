from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "test_data.csv"

df = pd.read_csv(DATA_PATH)

urls = [
    "https://www.musicvideoproduction.guru",
    "https://www.saffronart.com",
    "https://www.nerdscandy.com",
    "https://www.cryptocompare.com"
]

features = [
    "URL",
    "URLLength",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "label"
]

for url in urls:
    result = df[df["URL"].astype(str).str.rstrip("/") == url.rstrip("/")]

    if not result.empty:
        print("\nURL:", url)
        print(result[features].to_string(index=False))
    else:
        print("\nURL not found:", url)
