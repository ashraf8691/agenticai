import streamlit as st
import pandas as pd
import pickle
import os

# ------------------------------
# 🎓 APP CONFIGURATION
# ------------------------------
st.set_page_config(page_title="Student Retention and Management", layout="wide")

st.title("🎓 Student Retention and Management System")
st.markdown("Predict whether a student is likely to **drop out or continue** based on given parameters.")

# ------------------------------
# 🧩 LOAD MODEL FILES SAFELY
# ------------------------------
model_dir = "model"

required_files = [
    "random_forest_model.pkl",
    "scaler.pkl",
    "onehot_encoder.pkl",
    "training_columns.pkl"
]

missing = [f for f in required_files if not os.path.exists(os.path.join(model_dir, f))]

if missing:
    st.error(f"❌ Missing model files: {', '.join(missing)}")
    st.info("Please make sure all model files are placed inside a folder named 'model' in the project root.")
    st.stop()

with open(os.path.join(model_dir, 'random_forest_model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(model_dir, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

with open(os.path.join(model_dir, 'onehot_encoder.pkl'), 'rb') as f:
    encoder = pickle.load(f)

with open(os.path.join(model_dir, 'training_columns.pkl'), 'rb') as f:
    training_columns = pickle.load(f)

# ------------------------------
# 🧍‍♂️ USER INPUT SECTION
# ------------------------------
st.sidebar.header("📋 Enter Student Details")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
age = st.sidebar.slider("Age", 15, 30, 18)
attendance = st.sidebar.slider("Attendance Percentage", 0, 100, 80)
gpa = st.sidebar.slider("GPA", 0.0, 10.0, 7.5)
study_hours = st.sidebar.slider("Study Hours per Day", 0, 10, 4)
family_support = st.sidebar.selectbox("Family Support", ["Low", "Medium", "High"])
financial_status = st.sidebar.selectbox("Financial Status", ["Low", "Medium", "High"])
internet_access = st.sidebar.selectbox("Internet Access", ["Yes", "No"])
participation = st.sidebar.selectbox("Extracurricular Participation", ["Yes", "No"])

# Create DataFrame for input
input_data = pd.DataFrame({
    'Gender': [gender],
    'Age': [age],
    'Attendance': [attendance],
    'GPA': [gpa],
    'StudyHours': [study_hours],
    'FamilySupport': [family_support],
    'FinancialStatus': [financial_status],
    'InternetAccess': [internet_access],
    'Participation': [participation]
})

st.write("### 🧾 Entered Data")
st.dataframe(input_data)

# ------------------------------
# ⚙️ DATA PREPROCESSING
# ------------------------------
def preprocess_input(df):
    # Encode categorical columns using previously trained encoder
    cat_cols = ['Gender', 'FamilySupport', 'FinancialStatus', 'InternetAccess', 'Participation']
    num_cols = ['Age', 'Attendance', 'GPA', 'StudyHours']

    encoded = encoder.transform(df[cat_cols])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols))

    scaled = scaler.transform(df[num_cols])
    scaled_df = pd.DataFrame(scaled, columns=num_cols)

    processed_df = pd.concat([scaled_df, encoded_df], axis=1)
    processed_df = processed_df.reindex(columns=training_columns, fill_value=0)
    return processed_df

# ------------------------------
# 🚀 PREDICTION
# ------------------------------
if st.button("🔮 Predict Dropout"):
    try:
        processed_input = preprocess_input(input_data)
        prediction = model.predict(processed_input)[0]
        probability = model.predict_proba(processed_input)[0][1] * 100

        if prediction == 1:
            st.error(f"⚠️ The student is **likely to drop out** (Probability: {probability:.2f}%)")
        else:
            st.success(f"✅ The student is **likely to continue** (Probability: {100 - probability:.2f}%)")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

# ------------------------------
# 📊 FOOTER INFO
# ------------------------------
st.markdown("---")
st.markdown("**Developed by Team – Student Retention Project**  \nModel: Random Forest | Framework: Streamlit | Language: Python")
