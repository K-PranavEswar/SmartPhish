import os
import time
from dotenv import load_dotenv

load_dotenv()

PRIMARY_MODEL = "gemini-3.5-flash-lite"
BACKUP_MODEL = "gemini-3.8-flash"

def generate_explanation(client, model, prompt):
    response = client.models.generate_content(
        model=model,
        contents=prompt
    )
    return response.text

def is_temporary_error(error):
    message = str(error).upper()
    return any(code in message for code in [
        "429",
        "500",
        "502",
        "503",
        "504",
        "UNAVAILABLE",
        "RESOURCE_EXHAUSTED",
        "INTERNAL"
    ])

def explain_prediction(url, prediction, risk_score, features):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return (
            "AI explanation is unavailable because the Gemini API key "
            "is not configured. The ML prediction is still available."
        )

    try:
        from google import genai
        client = genai.Client(api_key=api_key)

        label = "Potential Phishing" if prediction == 0 else "Likely Legitimate"

        selected_features = {
            key: features[key]
            for key in [
                "URLLength",
                "DomainLength",
                "IsDomainIP",
                "NoOfSubDomain",
                "HasObfuscation",
                "NoOfOtherSpecialCharsInURL",
                "IsHTTPS"
            ]
            if key in features
        }

        prompt = f"""
You are an AI assistant explaining a phishing URL detection result.

URL: {url}
Machine Learning Prediction: {label}
Estimated Phishing Probability: {risk_score}%

Extracted URL Features:
{selected_features}

Instructions:
1. Explain the prediction in simple English.
2. Explain relevant URL characteristics.
3. Clarify that the probability is a model estimate, not a confirmed security verdict.
4. Never claim that a website is definitely safe or malicious.
5. Provide 2 or 3 practical safety tips.
6. Do not ask the user to open the URL.
7. Do not invent website reputation, ownership or security information.
8. Keep the explanation concise and easy to understand.
"""

        models = [PRIMARY_MODEL, BACKUP_MODEL]
        errors = []

        for model in models:
            for attempt in range(2):
                try:
                    print(f"Trying Gemini model: {model}, attempt {attempt + 1}")

                    explanation = generate_explanation(
                        client,
                        model,
                        prompt
                    )

                    if explanation and explanation.strip():
                        print(f"Gemini explanation generated using {model}")
                        return explanation.strip()

                    raise ValueError("Gemini returned an empty response.")

                except Exception as error:
                    errors.append(f"{model}: {type(error).__name__}: {error}")
                    print(f"Gemini error: {errors[-1]}")

                    if not is_temporary_error(error):
                        break

                    if attempt == 0:
                        time.sleep(2)

        print("All Gemini attempts failed:")
        for error in errors:
            print(error)

        return (
            "AI explanation is temporarily unavailable. "
            "Both Gemini model attempts failed. "
            "The machine learning prediction is still available. "
            "Please try again later."
        )

    except Exception as error:
        print(f"Gemini initialization error: {type(error).__name__}: {error}")
        return (
            "Gemini could not be initialized. "
            "The machine learning prediction is still available."
        )
