from flask import Flask, request, jsonify
import joblib
import numpy as np

# Initialize the Flask application
app = Flask(__name__)

print("--- Initializing API Server ---")

# --- 1. Load the AI Models ---
try:
    print("Loading 'scaler.joblib'...")
    scaler = joblib.load('scaler.joblib')
    print("Loading 'model.joblib'...")
    model = joblib.load('model.joblib')
    print("... Models loaded successfully!")
except FileNotFoundError:
    print("FATAL ERROR: 'model.joblib' or 'scaler.joblib' not found.")
    print("Please run 'train.py' first before starting the server.")
    exit()


# Define the order of features the model was trained on
# THIS IS VERY IMPORTANT! The order must match 'create_data.py'
FEATURE_ORDER = ['temperature', 'spo2', 'pulse', 'bmi', 'attendance_percentage']


# --- NEW SECTION: MULTILINGUAL TRANSLATIONS ---

translations = {
    "en": {
        "FEVER_DETECTED": "Fever Detected",
        "LOW_OXYGEN": "Low Oxygen Saturation",
        "HIGH_PULSE": "High Pulse Rate (Tachycardia)",
        "LOW_PULSE": "Low Pulse Rate (Bradycardia)",
        "AI_ANOMALY": "AI_ANOMALY_DETECTED",
        
        "REC_FEVER": "Student should visit the school nurse for follow-up.",
        "REC_LOW_OXYGEN": "URGENT: Student requires immediate medical check by a professional.",
        "REC_HIGH_PULSE": "Check if student was running. If at rest, monitor closely and inform nurse.",
        "REC_LOW_PULSE": "Student should be seen by the school nurse for monitoring.",
        "REC_AI_ANOMALY": "Subtle health pattern anomaly detected. Recommend teacher/counselor check on student's general well-being and notify parents to monitor.",
        "REC_NORMAL": "All vitals appear normal."
    },
    "kn": {
        "FEVER_DETECTED": "ಜ್ವರ ಪತ್ತೆಯಾಗಿದೆ",
        "LOW_OXYGEN": "ಕಡಿಮೆ ಆಮ್ಲಜನಕದ ಶುದ್ಧತ್ವ",
        "HIGH_PULSE": "ಅಧಿಕ ನಾಡಿ ಬಡಿತ (ಟಾಕಿಕಾರ್ಡಿಯಾ)",
        "LOW_PULSE": "ಕಡಿಮೆ ನಾಡಿ ಬಡಿತ (ಬ್ರಾಡಿಕಾರ್ಡಿಯಾ)",
        "AI_ANOMALY": "AI_ANOMALY_DETECTED",
        
        "REC_FEVER": "ವಿದ್ಯಾರ್ಥಿಯು ಹೆಚ್ಚಿನ ಚಿಕಿತ್ಸೆಗಾಗಿ ಶಾಲೆಯ ನರ್ಸ್ ಅನ್ನು ಭೇಟಿ ಮಾಡಬೇಕು.",
        "REC_LOW_OXYGEN": "ತುರ್ತು: ವಿದ್ಯಾರ್ಥಿಗೆ ವೃತ್ತಿಪರರಿಂದ ತಕ್ಷಣದ ವೈದ್ಯಕೀಯ ತಪಾಸಣೆ ಅಗತ್ಯವಿದೆ.",
        "REC_HIGH_PULSE": "ವಿದ್ಯಾರ್ಥಿ ಓಡುತ್ತಿದ್ದನೇ ಎಂದು ಪರೀಕ್ಷಿಸಿ. ವಿಶ್ರಾಂತಿಯಲ್ಲಿದ್ದರೆ, ಹತ್ತಿರದಿಂದ ಮೇಲ್ವಿಚಾರಣೆ ಮಾಡಿ ಮತ್ತು ನರ್ಸ್‌ಗೆ ತಿಳಿಸಿ.",
        "REC_LOW_PULSE": "ವಿದ್ಯಾರ್ಥಿಯನ್ನು ಮೇಲ್ವಿಚಾರಣೆಗಾಗಿ ಶಾಲೆಯ ನರ್ಸ್ ನೋಡಬೇಕು.",
        "REC_AI_ANOMALY": "ಸೂಕ್ಷ್ಮ ಆರೋಗ್ಯ ಮಾದರಿಯ ಅಸಂಗತತೆ ಪತ್ತೆಯಾಗಿದೆ. ಶಿಕ್ಷಕರು/ಸಮಾಲೋಚಕರು ವಿದ್ಯಾರ್ಥಿಯ ಯೋಗಕ್ಷೇಮವನ್ನು ಪರಿಶೀಲಿಸಲು ಮತ್ತು ಪೋಷಕರಿಗೆ ತಿಳಿಸಲು ಶಿಫಾರಸು ಮಾಡಿ.",
        "REC_NORMAL": "ಎಲ್ಲಾ ಪ್ರಮುಖ ಚಿಹ್ನೆಗಳು ಸಾಮಾನ್ಯವಾಗಿ ಕಾಣಿಸುತ್ತವೆ."
    },
    "hi": {
        "FEVER_DETECTED": "बुखार का पता चला",
        "LOW_OXYGEN": "कम ऑक्सीजन संतृप्ति",
        "HIGH_PULSE": "उच्च नाड़ी दर (टैचीकार्डिया)",
        "LOW_PULSE": "कम नाड़ी दर (ब्रैडीकार्डिया)",
        "AI_ANOMALY": "AI_ANOMALY_DETECTED",
        
        "REC_FEVER": "छात्र को अनुवर्ती कार्रवाई के लिए स्कूल नर्स के पास जाना चाहिए।",
        "REC_LOW_OXYGEN": "अत्यावश्यक: छात्र को एक पेशेवर द्वारा तत्काल चिकित्सा जांच की आवश्यकता है।",
        "REC_HIGH_PULSE": "जांचें कि क्या छात्र दौड़ रहा था। यदि आराम कर रहा है, तो बारीकी से निगरानी करें और नर्स को सूचित करें।",
        "REC_LOW_PULSE": "छात्र को निगरानी के लिए स्कूल नर्स द्वारा देखा जाना चाहिए।",
        "REC_AI_ANOMALY": "सूक्ष्म स्वास्थ्य पैटर्न विसंगति का पता चला। शिक्षक/परामर्शदाता को छात्र की सामान्य भलाई की जांच करने और माता-पिता को निगरानी के लिए सूचित करने की सलाह दें।",
        "REC_NORMAL": "सभी महत्वपूर्ण संकेत सामान्य दिखाई देते हैं।"
    }
}
# --- END OF TRANSLATIONS ---


# --- 2. The Rule-Based Engine (For immediate alerts) ---
def run_rule_engine(data, lang):
    """Checks data for simple, obvious rule-based violations."""
    alerts = []
    
    # Rule 1: Fever
    if data['temperature'] > 100.4:
        alerts.append("FEVER_DETECTED")
        
    # Rule 2: Low Oxygen
    if data['spo2'] < 95:
        alerts.append("LOW_OXYGEN")
        
    # Rule 3: High Pulse (at rest)
    if data['pulse'] > 120:
        alerts.append("HIGH_PULSE")

    # Rule 4: Low Pulse (at rest)
    if data['pulse'] < 60:
        alerts.append("LOW_PULSE")
    
    return alerts


# --- 3. The Recommendation Engine (Your "Suggests Action") ---
def get_recommendations(alert_keys, lang):
    """
    Looks up the translated alert and recommendation strings
    based on the language code and a list of alert keys.
    """
    
    # Get the correct language dictionary, default to 'en' if not found
    lang_dict = translations.get(lang, translations['en'])
    
    # If there are no alerts, return the "normal" recommendation
    if not alert_keys:
        return [], [lang_dict.get("REC_NORMAL", "All vitals appear normal.")]
    
    translated_alerts = []
    translated_recs = []
    
    # Loop through each alert key
    for key in alert_keys:
        # Get the translated alert string
        translated_alerts.append(lang_dict.get(key, key)) # Fallback to the key itself
        
        # Find the matching recommendation key (e.g., "FEVER_DETECTED" -> "REC_FEVER")
        # We need a special case for the AI anomaly key
        rec_key_base = key
        if key == "AI_ANOMALY_DETECTED":
            rec_key_base = "AI_ANOMALY"
            
        rec_key = "REC_" + rec_key_base
        
        # Get the translated recommendation string
        translated_recs.append(lang_dict.get(rec_key, "No specific recommendation."))
        
    return translated_alerts, translated_recs


# --- 4. The Main API Endpoint ---
# This is the "brain" that combines everything.
@app.route('/analyze', methods=['POST'])
def analyze_health_data():
    """Receives data, runs all checks, and returns a JSON response."""
    try:
        # Get the JSON data sent from the web/mobile app
        data = request.json
        
        # --- NEW: Get the language code from the request ---
        # Default to 'en' (English) if no language is provided
        language_code = data.get('language', 'en')

        # --- Part 1: Run the Rule-Based Engine ---
        # Pass the language_code to the function
        rule_alerts_keys = run_rule_engine(data, language_code)
        
        # --- Part 2: Run the AI Model ---
        
        # 1. Prepare data for the model
        try:
            features = [data[key] for key in FEATURE_ORDER]
        except KeyError as e:
            return jsonify({
                "status": "error",
                "message": f"Missing data key: {e}"
            }), 400
        
        # 2. Scale the data
        scaled_features = scaler.transform([features])
        
        # 3. Get the AI prediction
        prediction = model.predict(scaled_features)
        
        # --- Part 3: Combine Alert Keys ---
        all_alert_keys = list(rule_alerts_keys) # Start with alerts from the rules
        
        # If the AI found an anomaly AND no rules were broken, add the AI alert
        if prediction[0] == -1 and not rule_alerts_keys:
            all_alert_keys.append("AI_ANOMALY_DETECTED")
        
        # --- Part 4: Get Translated Recommendations ---
        # Pass the keys and language code to get translated strings
        final_alerts, final_recommendations = get_recommendations(all_alert_keys, language_code)
        
        # --- Part 5: Send the final JSON response ---
        return jsonify({
            "status": "success",
            "alerts": final_alerts,
            "recommendations": final_recommendations,
            "is_anomaly_by_ai": bool(prediction[0] == -1)
        })

    except Exception as e:
        # Catch any other errors
        return jsonify({"status": "error", "message": str(e)}), 400


# --- 5. Start the Server ---
if __name__ == '__main__':
    print("--- Server is starting! ---")
    print("Your 'Processing Layer' is now running.")
    print("It is listening for requests at: http://127.0.0.1:5000/analyze")
    # 'host="0.0.0.0"' makes it accessible on your local network
    app.run(debug=True, host="0.0.0.0", port=5000)