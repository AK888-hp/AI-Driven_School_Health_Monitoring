import pandas as pd
import numpy as np

# Define the number of "normal" students to simulate
NUM_SAMPLES = 1000

print(f"Generating {NUM_SAMPLES} samples of 'normal' health data...")

# Create the data
data = {
    # Temperature: Centered around 98.6°F, small standard deviation
    'temperature': np.random.normal(loc=98.6, scale=0.4, size=NUM_SAMPLES),
    
    # SpO2: Centered around 98.5%, very small deviation, clipped (forced) between 96 and 100
    'spo2': np.clip(np.random.normal(loc=98.5, scale=0.5, size=NUM_SAMPLES), 96, 100),
    
    # Pulse (at rest): Centered around 80 bpm, clipped between 65 and 95
    'pulse': np.clip(np.random.normal(loc=80, scale=5, size=NUM_SAMPLES), 65, 95),
    
    # BMI: Centered around 18 (this is just an example value)
    'bmi': np.random.normal(loc=18, scale=1.5, size=NUM_SAMPLES),
    
    # Attendance: High percentage, centered around 95%
    'attendance_percentage': np.clip(np.random.normal(loc=95, scale=2, size=NUM_SAMPLES), 85, 100)
}

# Convert to a pandas DataFrame
df = pd.DataFrame(data)

# Round the values to make them look more realistic
df['temperature'] = df['temperature'].round(1)
df['spo2'] = df['spo2'].round(0)
df['pulse'] = df['pulse'].round(0)
df['bmi'] = df['bmi'].round(1)
df['attendance_percentage'] = df['attendance_percentage'].round(0)

# Save to a CSV file
df.to_csv('normal_data.csv', index=False)

print("--------------------------------------------------")
print("Successfully created 'normal_data.csv'!")
print("Here is a sample of your data:")
print(df.head())
print("--------------------------------------------------")