from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "ml" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLD",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS"
]

NUMERIC_FEATURES = [column for column in FEATURE_COLUMNS if column != "TLD"]
CATEGORICAL_FEATURES = ["TLD"]

def load_dataset(filename):
    df = pd.read_csv(DATA_DIR / filename)
    X = df[FEATURE_COLUMNS].copy()
    y = df["label"].astype(int)
    X["TLD"] = X["TLD"].fillna("unknown").astype(str)
    return X, y

def create_preprocessor(scale_numeric):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

def evaluate_model(name, model, X, y):
    predictions = model.predict(X)
    phishing_f1 = f1_score(y, predictions, pos_label=0, zero_division=0)
    phishing_precision = precision_score(y, predictions, pos_label=0, zero_division=0)
    phishing_recall = recall_score(y, predictions, pos_label=0, zero_division=0)
    accuracy = accuracy_score(y, predictions)
    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Phishing Precision: {phishing_precision:.4f}")
    print(f"Phishing Recall: {phishing_recall:.4f}")
    print(f"Phishing F1-score: {phishing_f1:.4f}")
    return phishing_f1

def main():
    print("Loading datasets...")
    X_train, y_train = load_dataset("new_train_data.csv")
    X_val, y_val = load_dataset("new_validation_data.csv")
    X_test, y_test = load_dataset("new_test_data.csv")

    models = {
        "Logistic Regression": Pipeline([
            ("preprocessor", create_preprocessor(True)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", create_preprocessor(False)),
            ("classifier", RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=2, n_jobs=-1, class_weight="balanced", random_state=42))
        ]),
        "XGBoost": Pipeline([
            ("preprocessor", create_preprocessor(False)),
            ("classifier", XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, objective="binary:logistic", eval_metric="logloss", n_jobs=-1, random_state=42))
        ])
    }

    results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        score = evaluate_model(name, model, X_val, y_val)
        results[name] = {"model": model, "score": score}

    best_name = max(results, key=lambda name: results[name]["score"])
    best_model = results[best_name]["model"]

    print("\n" + "=" * 50)
    print(f"BEST MODEL: {best_name}")
    print(f"Validation Phishing F1: {results[best_name]['score']:.4f}")

    print("\nFINAL TEST EVALUATION")
    print("=" * 50)

    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)
    classes = list(best_model.classes_)
    phishing_index = classes.index(0)
    phishing_probabilities = probabilities[:, phishing_index]

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Phishing Precision: {precision_score(y_test, predictions, pos_label=0, zero_division=0):.4f}")
    print(f"Phishing Recall: {recall_score(y_test, predictions, pos_label=0, zero_division=0):.4f}")
    print(f"Phishing F1-score: {f1_score(y_test, predictions, pos_label=0, zero_division=0):.4f}")
    print(f"ROC-AUC: {roc_auc_score((y_test == 0).astype(int), phishing_probabilities):.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=["Phishing", "Legitimate"], zero_division=0))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    model_path = MODEL_DIR / "url_only_model.joblib"
    joblib.dump(best_model, model_path)

    print(f"\nBest model saved to: {model_path}")
    print("\nTraining and evaluation completed.")

if __name__ == "__main__":
    main()
