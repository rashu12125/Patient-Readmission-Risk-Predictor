import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# --- 1. LOAD THE 1.5 LAKH DATASET ---
DATA_FILE = "universal_hospital_data.csv"
print(f"📂 Loading {DATA_FILE}...")

try:
    df = pd.read_csv(DATA_FILE)
except:
    print("❌ File not found! Run 'generate_dataset.py' first.")
    exit()

# --- 2. PREPROCESSING ---
print("⚙️ Preprocessing Data...")

# Clean '5+' in admissions to number
df['Num_Past_Admissions'] = df['Num_Past_Admissions'].replace('5+', 6).astype(int)

# Encode Diagnosis & Gender (Text -> Numbers)
le_diag = LabelEncoder()
df['Diagnosis_Encoded'] = le_diag.fit_transform(df['Primary_Diagnosis'])

le_gen = LabelEncoder()
df['Gender_Encoded'] = le_gen.fit_transform(df['Gender'])

# Select Features
X = df[['Age', 'Gender_Encoded', 'Diagnosis_Encoded', 'Num_Past_Admissions', 
        'Length_of_Stay', 'Num_Medications', 'Systolic_BP', 'Serum_Creatinine', 'HbA1c', 'BMI', 'Smoker_Status']]
y = df['Readmitted_LessThan_30Days']

# --- 3. TRAIN XGBOOST ---
print(f"🧠 Training XGBoost on {len(df)} records...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=100)
model.fit(X_train, y_train)

# Accuracy
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"🎯 Model Accuracy on Large Dataset: {acc*100:.2f}%")

# --- 4. SAVE MODEL & ENCODERS ---
with open('general_model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'le_diag': le_diag, 'le_gen': le_gen}, f)

print("💾 Saved 'general_model.pkl'. Ready for App!")