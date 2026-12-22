<div align="center">

# 🛡️ SmartPhish

### Intelligent Phishing URL Detection & AI-Powered Risk Explainer

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-189AB4?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-GenAI-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![SQLite](https://img.shields.io/badge/SQLite-History-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)

[Overview](#-overview) • [Features](#-features) • [How It Works](#-how-it-works) • [Tech Stack](#-tech-stack) • [Project Structure](#-project-structure) • [Getting Started](#-getting-started) • [Disclaimer](#-disclaimer)

</div>

---

## 🎯 Overview

**SmartPhish** is a machine learning and generative AI web application designed to analyze URLs for potential phishing indicators. By combining **lexical & structural URL feature extraction**, **supervised ML classification**, and **Google Gemini explanations**, SmartPhish not only estimates whether a link looks suspicious or legitimate, but also explains *why* in plain, actionable language.

### Purpose
- **Detect suspicious URL patterns** using 19 extracted URL characteristics without needing to visit or load the target webpage.
- **Demystify ML predictions** with concise, human-readable explanations and practical safety tips powered by Gemini.
- **Track & review scans** locally through a persistent SQLite scan history dashboard.

---

## ✨ Features

| Module | What It Does |
| :--- | :--- |
| 🔍 **URL Scanner** | Analyzes any `http://` or `https://` URL, computes an estimated phishing probability, and displays the classification (`Phishing` / `Likely Legitimate`). |
| 🧠 **AI Risk Explainer** | Uses Google Gemini (`gemini-3.5-flash-lite` with `gemini-3.8-flash` fallback) to explain key URL traits and provide 2–3 safety tips. |
| 🗂️ **Scan History** | Persists every scan (timestamp, URL, prediction, risk score, explanation) in SQLite with options to delete individual records or clear all history. |
| 🎨 **Editorial UI/UX** | Custom Streamlit interface styled with an ivory palette, `DM Sans` & `JetBrains Mono` typography, and clean multi-page navigation (`URL Scanner`, `History`, `About`). |
| ⚙️ **ML Training Pipeline** | Includes scripts to prepare splits, inspect feature patterns, and benchmark **Logistic Regression**, **Random Forest**, and **XGBoost** on phishing F1-score. |

---

## 🔄 How It Works

```mermaid
flowchart LR
    A["🔗 User Enters URL"] --> B["⚙️ Feature Extractor\n(19 URL Features)"]
    B --> C["🤖 ML Model\n(url_only_model.joblib)"]
    C --> D["📊 Prediction & Risk Score"]
    D --> E["✨ Gemini Explainer\n(Plain-English Summary)"]
    D --> F["🗄️ SQLite Database\n(scan_history.db)"]
```

<details>
<summary><b>📋 View the 19 Extracted URL Features</b></summary>

| Category | Features |
| :--- | :--- |
| **Length & Structure** | `URLLength`, `DomainLength`, `TLD`, `TLDLength`, `NoOfSubDomain` |
| **Protocol & Host** | `IsHTTPS`, `IsDomainIP` |
| **Obfuscation** | `HasObfuscation`, `NoOfObfuscatedChar`, `ObfuscationRatio` |
| **Character Composition** | `NoOfLettersInURL`, `LetterRatioInURL`, `NoOfDegitsInURL`, `DegitRatioInURL` |
| **Special Characters** | `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfAmpersandInURL`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL` |

</details>

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & UI** | Streamlit, Custom CSS (`DM Sans`, `JetBrains Mono`), Plotly, Matplotlib |
| **Machine Learning** | `scikit-learn` (Pipelines, `ColumnTransformer`, `LogisticRegression`, `RandomForestClassifier`), `xgboost` (`XGBClassifier`), `joblib`, `pandas`, `numpy` |
| **Generative AI** | `google-genai` (Gemini `3.5-flash-lite` & `3.8-flash` with retry/fallback) |
| **Database** | SQLite (`sqlite3`) |
| **Configuration** | `python-dotenv` |

---

## 📁 Project Structure

```text
SmartPhish/
├── app.py                          # Main Streamlit application & custom UI
├── requirements.txt                # Python dependencies
├── testdata.txt                    # Sample URLs for testing
├── README.txt                      # Quick setup notes & model limitation
├── features/
│   └── url_feature_extractor.py    # 19-feature lexical/structural URL extractor
├── genai/
│   └── explainer.py                # Gemini AI explanation generator + fallback
├── database/
│   └── history.py                  # SQLite CRUD operations for scan history
└── ml/
    ├── inspect_feature_patterns.py # Feature inspection utilities
    ├── prepare_new_dataset.py      # Dataset preparation script
    ├── split_new_data.py           # Train / validation / test splitter
    ├── train_new_models.py         # Model training & evaluation pipeline
    └── models/
        ├── url_only_model.joblib   # Active model used by app.py
        └── best_model.joblib       # Saved best-performing model artifact
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/K-PranavEswar/SmartPhish.git
cd SmartPhish
```

### 2. Create & Activate a Virtual Environment
```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key *(Optional)*
The ML scanner works out of the box. To enable AI-generated explanations, create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5. Run the App
```bash
streamlit run app.py
```

---

## ⚠️ Disclaimer

> [!WARNING]
> **Experimental Prototype:** The URL feature extractor in this application uses lexical URL-text calculations whose alignment with the original training dataset's feature-generation method has not been fully verified. Predictions and risk scores are **model estimates, not confirmed security verdicts**. Do **not** rely on this prototype to decide whether to enter passwords, payment information, or other sensitive data.
