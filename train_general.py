import pandas as pd
import numpy as np
import random

# --- CONFIGURATION ---
NUM_RECORDS = 150000  # 1.5 Lakh Records
OUTPUT_FILE = "universal_hospital_data.csv"

print(f"🚀 Generating {NUM_RECORDS} Synthetic Patient Records... Please wait.")

# --- 1. DEFINE DISEASE CATEGORIES & ICD CODES ---
# This ensures we cover "All Diseases" as requested by your teacher.
diagnoses = {
    'Cardiology': ['Heart Failure', 'Hypertension', 'Coronary Artery Disease', 'Arrhythmia'],
    'Respiratory': ['COPD', 'Pneumonia', 'Asthma', 'Acute Bronchitis'],
    'Neurology': ['Stroke', 'Migraine', 'Epilepsy', 'Alzheimers'],
    'Endocrine': ['Type 2 Diabetes', 'Thyroid Disorder', 'Obesity', 'Hypoglycemia'],
    'Orthopedics': ['Fracture', 'Osteoarthritis', 'Back Pain', 'Rheumatoid Arthritis'],
    'Infectious': ['Sepsis', 'Viral Infection', 'UTI', 'Gastroenteritis']
}

# Flatten the list for random selection
all_conditions = []
for category, conditions in diagnoses.items():
    for cond in conditions:
        all_conditions.extend([cond] * 5) # Weighting them equally

# --- 2. GENERATE RANDOM DATA ---
np.random.seed(42)

data = {
    'Patient_ID': np.arange(100000, 100000 + NUM_RECORDS),
    'Age': np.random.randint(18, 95, NUM_RECORDS),
    'Gender': np.random.choice(['Male', 'Female'], NUM_RECORDS),
    'Primary_Diagnosis': np.random.choice(all_conditions, NUM_RECORDS),
    'Num_Past_Admissions': np.random.choice([0, 1, 2, 3, 4, '5+'], NUM_RECORDS, p=[0.4, 0.25, 0.15, 0.1, 0.05, 0.05]),
    'Length_of_Stay': np.random.randint(1, 21, NUM_RECORDS), # Days
    'Num_Medications': np.random.randint(1, 20, NUM_RECORDS),
    
    # Lab Vitals (Simulated with variability)
    'Systolic_BP': np.random.randint(90, 180, NUM_RECORDS),
    'Serum_Creatinine': np.round(np.random.uniform(0.5, 3.0, NUM_RECORDS), 1),
    'HbA1c': np.round(np.random.uniform(4.0, 12.0, NUM_RECORDS), 1),
    'BMI': np.round(np.random.uniform(18.5, 40.0, NUM_RECORDS), 1),
    'Smoker_Status': np.random.choice([0, 1], NUM_RECORDS, p=[0.7, 0.3])
}

df = pd.DataFrame(data)

# --- 3. APPLY MEDICAL LOGIC FOR READMISSION (TARGET) ---
# We make the target realistic: Sicker/Older people are more likely to be readmitted.
def calculate_risk(row):
    risk_score = 0
    
    # Age Factor
    if row['Age'] > 70: risk_score += 3
    elif row['Age'] > 50: risk_score += 1
    
    # Disease Factor
    diag = row['Primary_Diagnosis']
    if diag in ['Heart Failure', 'Sepsis', 'Stroke', 'COPD']: risk_score += 4
    elif diag in ['Pneumonia', 'Diabetes']: risk_score += 2
    
    # Vitals Factor
    if row['Systolic_BP'] > 160: risk_score += 2
    if row['Serum_Creatinine'] > 1.5: risk_score += 2
    if row['Num_Past_Admissions'] == '5+': risk_score += 3
    
    # Random Noise (Real life is unpredictable)
    risk_score += np.random.normal(0, 2)
    
    return 1 if risk_score > 8 else 0

print("⚙️ Applying Clinical Logic to Target Variable...")
df['Readmitted_LessThan_30Days'] = df.apply(calculate_risk, axis=1)

# --- 4. SAVE ---
df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ SUCCESS! Generated '{OUTPUT_FILE}' with {len(df)} rows.")
print("👉 You can now show this CSV to your teacher.")