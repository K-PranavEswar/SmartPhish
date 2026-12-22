FAKEURL DETECTION - STREAMLIT APP

1. Extract this folder into your existing project or copy these files into the matching folders.
2. Ensure ml/models/best_model.joblib is present.
3. Activate your virtual environment.
4. Install packages:
   pip install -r requirements.txt
5. Optional Gemini setup:
   Copy .env.example to .env and add your Gemini API key.
6. Start the app:
   streamlit run app.py

IMPORTANT MODEL LIMITATION
The URL feature extractor in this starter app uses simple URL-text calculations.
The original PhiUSIIL dataset feature definitions have not been verified against these calculations.
Therefore, the displayed predictions are experimental and must not be presented as validated real-world phishing detection until the extractor is checked against the dataset's original feature-generation method.
Do not use this prototype to decide whether to enter passwords, payment information, or other sensitive data.
