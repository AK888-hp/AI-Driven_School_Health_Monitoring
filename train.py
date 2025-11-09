import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

print("--- Starting Model Training ---")

# --- 1. Load Data ---
print("Loading 'normal_data.csv'...")
try:
    df = pd.read_csv('normal_data.csv')
except FileNotFoundError:
    print("ERROR: 'normal_data.csv' not found.")
    print("Please run 'create_data.py' first.")
    exit()

# --- 2. Train the Scaler ---
# A scaler ensures 'pulse' (e.g., 80) and 'bmi' (e.g., 18)
# are treated with equal importance by the AI model.
print("Training the StandardScaler...")
scaler = StandardScaler()

# Fit the scaler to the data and transform it
df_scaled = scaler.fit_transform(df)

# Save the fitted scaler to a file for the API to use
joblib.dump(scaler, 'scaler.joblib')
print("... 'scaler.joblib' saved successfully.")


# --- 3. Train the AI Model (Isolation Forest) ---
# 'contamination=0.05' tells the model we expect about 5% 
# of our "normal" data might actually be a bit weird (anomalous).
print("Training the IsolationForest AI model...")
model = IsolationForest(contamination=0.05, random_state=42)

# Train the model on the scaled, normal data
model.fit(df_scaled)
print("... Model training complete.")

# Save the trained model to a file for the API to use
joblib.dump(model, 'model.joblib')
print("... 'model.joblib' saved successfully.")
print("\n--- All models trained and saved! ---")