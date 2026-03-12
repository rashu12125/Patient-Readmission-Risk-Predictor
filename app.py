import streamlit as st
import pandas as pd
import numpy as np
import pickle
import time
import json
import os
import streamlit.components.v1 as components
from xgboost import XGBClassifier

# --- CONFIG ---
st.set_page_config(page_title="Clinic Portal", layout="wide", page_icon="🏥")
USER_DB_FILE = 'users.json'
SETTINGS_DB_FILE = 'settings.json'

# --- LOAD CSS ---
with open('style.css') as f:
    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# --- SESSION STATE ---
if 'page' not in st.session_state: st.session_state['page'] = 'landing'
if 'logged_in' not in st.session_state: st.session_state.update({'logged_in': False, 'user_role': None, 'username': ''})

# --- UTILS ---
def load_users():
    if not os.path.exists(USER_DB_FILE): return {"admin": "1234"}
    with open(USER_DB_FILE, 'r') as f: return json.load(f)

def save_user(u, p):
    users = load_users()
    users[u] = p
    with open(USER_DB_FILE, 'w') as f: json.dump(users, f)

def load_settings():
    default = {"clinic_name": "City General Hospital", "doctor_name": "Dr. Ravneet Kaur", "contact": "123 Health Ave, Mohali"}
    if not os.path.exists(SETTINGS_DB_FILE): return default
    with open(SETTINGS_DB_FILE, 'r') as f: return json.load(f)

def save_settings(name, doc, contact):
    with open(SETTINGS_DB_FILE, 'w') as f: json.dump({"clinic_name": name, "doctor_name": doc, "contact": contact}, f)

clinic_settings = load_settings()

# LOAD MODEL
try:
    with open('real_130k_model.pkl', 'rb') as f:
        saved_data = pickle.load(f)
        model = saved_data['model']
        le_diag = saved_data['le_diag']
        le_gen = saved_data['le_gen']
        disease_options = list(le_diag.classes_)
except:
    model = None
    disease_options = ['Circulatory', 'Respiratory', 'Digestive', 'Diabetes', 'Injury', 'Other']

# ==========================================
# 1. LANDING PAGE
# ==========================================
if not st.session_state['logged_in']:
    if st.session_state['page'] == 'landing':
        st.markdown(f"<br><br><h1 style='font-size: 3rem;'>🏥 {clinic_settings['clinic_name']}</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #64748b; font-size: 1.2rem;'>Advanced AI Patient Readmission System</p><br>", unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("### Select User Role")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("👨‍🦰 PATIENT", use_container_width=True): 
                    st.session_state['page'] = 'login_patient'; st.rerun()
            with c2:
                if st.button("💼 STAFF", use_container_width=True): 
                    st.session_state['page'] = 'login_staff'; st.rerun()

    # ==========================================
    # 2. LOGIN PAGES
    # ==========================================
    elif st.session_state['page'] in ['login_patient', 'login_staff']:
        role = "Patient" if st.session_state['page'] == 'login_patient' else "Staff"
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("⬅ Go Back", use_container_width=False): 
                st.session_state['page'] = 'landing'; st.rerun()
            
            st.markdown(f"## {role} Access")
            st.markdown("---")
            
            if role == "Patient":
                tab1, tab2 = st.tabs(["Login", "Register"])
                with tab1:
                    u = st.text_input("Patient ID", key="u"); p = st.text_input("Password", type="password", key="p")
                    if st.button("Login", type="primary"):
                        db = load_users()
                        if u in db and db[u] == p:
                            st.toast(f"Welcome, {u}!", icon="👋")
                            time.sleep(1)
                            st.session_state.update({'logged_in': True, 'username': u, 'user_role': 'patient', 'page': 'dashboard'})
                            st.rerun()
                        else: st.error("Invalid ID or Password")
                with tab2:
                    nu = st.text_input("Create ID"); np = st.text_input("Create Password", type="password")
                    if st.button("Register"): save_user(nu, np); st.success("Account Created! You can now login.")
            else:
                u = st.text_input("Admin ID", key="su"); p = st.text_input("Password", type="password", key="sp")
                if st.button("Staff Login", type="primary"):
                    if u == "admin" and p == "1234":
                        st.toast(f"Welcome Administrator", icon="🔒")
                        time.sleep(1)
                        st.session_state.update({'logged_in': True, 'username': 'Administrator', 'user_role': 'staff', 'page': 'dashboard'})
                        st.rerun()
                    else: st.error("Access Denied")

# ==========================================
# 3. DASHBOARD (LOGGED IN)
# ==========================================
else:
    # --- SIDEBAR (FIXED DOCTOR NAME) ---
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=80)
        st.markdown(f"### Welcome")
        st.info(f"👤 **{st.session_state['username']}**")
        st.success(f"👨‍⚕️ **{clinic_settings['doctor_name']}**") # <--- DOCTOR NAME FIXED
        st.markdown("---")
        if st.button("🚪 LOGOUT", use_container_width=True): 
            st.session_state.update({'logged_in': False, 'page': 'landing'}); st.rerun()

    if st.session_state['user_role'] == 'staff':
        st.title("⚙️ Clinic Configuration")
        with st.form("set"):
            n = st.text_input("Clinic Name", clinic_settings['clinic_name'])
            d = st.text_input("Doctor Name", clinic_settings['doctor_name'])
            c = st.text_input("Address", clinic_settings['contact'])
            if st.form_submit_button("💾 Save Settings"): save_settings(n, d, c); st.success("Updated!"); time.sleep(1); st.rerun()

    elif st.session_state['user_role'] == 'patient':
        if st.session_state['page'] == 'dashboard':
            st.title("📋 Health Assessment")
            st.markdown("Please provide your current health details below.")
            st.markdown("---")
            
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Profile")
                age = st.slider("Age", 10, 100, 65)
                gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
                diagnosis = st.selectbox("Primary Diagnosis", disease_options)
                prev_diag = st.slider("Total Diagnoses History", 1, 15, 3)
            with c2:
                st.subheader("Vitals & Stay")
                time_hosp = st.slider("Hospital Stay (Days)", 1, 14, 3)
                num_meds = st.slider("Medications Count", 1, 50, 10)
                num_labs = st.slider("Lab Tests Count", 1, 100, 30)

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🚀 ANALYZE READMISSION RISK", use_container_width=True, type="primary"):
                st.session_state['inputs'] = {
                    'age': age, 'gender': gender, 'diag': diagnosis, 
                    'time': time_hosp, 'labs': num_labs, 'meds': num_meds, 'n_diag': prev_diag
                }
                st.session_state['page'] = 'report'; st.rerun()

        # ==========================================
        # 4. REPORT PAGE (CLEAN LAYOUT)
        # ==========================================
        elif st.session_state['page'] == 'report':
            vals = st.session_state['inputs']
            
            # Sidebar Nav
            if st.sidebar.button("⬅ Edit Data"): st.session_state['page'] = 'dashboard'; st.rerun()

            # Logic
            if model:
                g_c = le_gen.transform([vals['gender']])[0]; d_c = le_diag.transform([vals['diag']])[0]
                vec = np.array([[vals['age'], g_c, d_c, vals['time'], vals['labs'], vals['meds'], vals['n_diag']]])
                prob = model.predict_proba(vec)[0][1]; risk = int(prob * 100)
            else:
                sim = 10 + (vals['age']*0.4) + (vals['meds']*1.2) + (vals['time']*2); risk = int(min(max(sim, 5), 99))

            # Colors
            risk_color = "#dc2626" if risk > 50 else "#16a34a" # Red / Green
            bg_color = "#fef2f2" if risk > 50 else "#f0fdf4"
            risk_text = "HIGH RISK" if risk > 50 else "LOW RISK"
            rec_text = "Urgent Follow-up Required (72 hrs)" if risk > 50 else "Routine Annual Check-up"

            # --- CLEAN HTML GENERATION (NO INDENTATION) ---
            html = f"""
<div style="font-family: 'Inter', sans-serif; color: #333;">
<div style="display: flex; align-items: center; border-bottom: 2px solid #e5e7eb; padding-bottom: 20px; margin-bottom: 30px;">
<img src="https://cdn-icons-png.flaticon.com/512/3063/3063176.png" style="width: 60px; height: 60px; margin-right: 20px;">
<div>
<h2 style="margin: 0; color: #0284c7; text-transform: uppercase;">{clinic_settings['clinic_name']}</h2>
<p style="margin: 0; color: #64748b; font-weight: 600;">Patient Readmission Risk Report</p>
</div>
</div>
<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; background: #f8fafc; padding: 20px; border-radius: 12px; margin-bottom: 30px; border: 1px solid #e2e8f0;">
<div><b>Patient:</b> {st.session_state['username']}</div>
<div><b>ID:</b> PT-{np.random.randint(1000,9999)}</div>
<div><b>Age/Sex:</b> {vals['age']} / {vals['gender']}</div>
<div><b>Doctor:</b> {clinic_settings['doctor_name']}</div>
</div>
<div style="text-align: center; padding: 40px; background-color: {bg_color}; border-radius: 16px; border: 2px solid {risk_color}; margin-bottom: 30px;">
<h3 style="margin: 0; color: #64748b; font-size: 1rem; text-transform: uppercase;">Readmission Probability (30 Days)</h3>
<div style="font-size: 4rem; font-weight: 800; color: {risk_color}; margin: 10px 0;">{risk}%</div>
<div style="font-size: 1.5rem; font-weight: 700; color: {risk_color};">{risk_text}</div>
</div>
<div style="margin-bottom: 30px;">
<h3 style="border-left: 5px solid #0284c7; padding-left: 15px; color: #0f172a;">Clinical Observations</h3>
<ul style="line-height: 1.8; color: #475569;">
<li><b>Demographics:</b> Patient is {vals['age']} years old.</li>
<li><b>Medication Load:</b> Currently on {vals['meds']} medications.</li>
<li><b>Stay Duration:</b> Last admission was {vals['time']} days.</li>
<li><b>Diagnosis:</b> Primary condition is {vals['diag']}.</li>
</ul>
</div>
<div style="background-color: #0f172a; color: white; padding: 20px; border-radius: 12px;">
<h4 style="margin: 0 0 10px 0; color: #38bdf8;">AI Recommendation</h4>
<p style="margin: 0; font-size: 1.1rem;">{rec_text}</p>
</div>
<div style="text-align: center; color: #94a3b8; font-size: 0.8rem; margin-top: 40px; border-top: 1px solid #e2e8f0; padding-top: 20px;">
{clinic_settings['contact']} | Generated by AI Prediction Engine v2.0
</div>
</div>
"""
            st.markdown(html, unsafe_allow_html=True)
            
            # Print Button
            components.html("""
            <script>function printReport() {window.print()}</script>
            <div style='text-align: center; margin-top: 30px;'>
                <button onclick="printReport()" style="background-color: #333; color: white; padding: 12px 30px; border: none; border-radius: 50px; font-weight: bold; cursor: pointer; font-family: sans-serif;">
                    🖨️ Print Official Report
                </button>
            </div>
            """, height=100)