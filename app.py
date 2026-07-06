import streamlit as st
import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/student_model.pkl")

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction System")

st.write("""
This machine learning application predicts whether a student is likely to **Pass**
or be **At Risk** based on academic, demographic, and learning-related information.
""")

st.subheader("Enter Student Details")

# School and demographic details
school = st.selectbox("School", ["GP", "MS"])
sex = st.selectbox("Sex", ["F", "M"])
age = st.number_input("Age", min_value=15, max_value=22, value=16)
address = st.selectbox("Address Type", ["U", "R"])
famsize = st.selectbox("Family Size", ["LE3", "GT3"])
Pstatus = st.selectbox("Parent Cohabitation Status", ["T", "A"])

# Parent education and jobs
Medu = st.slider("Mother's Education Level", 0, 4, 2)
Fedu = st.slider("Father's Education Level", 0, 4, 2)

Mjob = st.selectbox("Mother's Job", ["teacher", "health", "services", "at_home", "other"])
Fjob = st.selectbox("Father's Job", ["teacher", "health", "services", "at_home", "other"])

reason = st.selectbox("Reason for Choosing School", ["home", "reputation", "course", "other"])
guardian = st.selectbox("Guardian", ["mother", "father", "other"])

# Study-related details
traveltime = st.slider("Travel Time", 1, 4, 1)
studytime = st.slider("Weekly Study Time", 1, 4, 2)
failures = st.slider("Past Class Failures", 0, 4, 0)

schoolsup = st.selectbox("Extra Educational Support", ["yes", "no"])
famsup = st.selectbox("Family Educational Support", ["yes", "no"])
paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
activities = st.selectbox("Extra-curricular Activities", ["yes", "no"])
nursery = st.selectbox("Attended Nursery School", ["yes", "no"])
higher = st.selectbox("Wants Higher Education", ["yes", "no"])
internet = st.selectbox("Internet Access at Home", ["yes", "no"])
romantic = st.selectbox("In a Romantic Relationship", ["yes", "no"])

# Lifestyle and academic details
famrel = st.slider("Family Relationship Quality", 1, 5, 3)
freetime = st.slider("Free Time After School", 1, 5, 3)
goout = st.slider("Going Out with Friends", 1, 5, 3)
Dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1)
Walc = st.slider("Weekend Alcohol Consumption", 1, 5, 1)
health = st.slider("Health Status", 1, 5, 3)
absences = st.number_input("Number of School Absences", min_value=0, max_value=100, value=5)

G1 = st.slider("First Period Grade", 0, 20, 10)
G2 = st.slider("Second Period Grade", 0, 20, 10)

# Create input dataframe with the same columns used during model training
input_data = pd.DataFrame({
    "school": [school],
    "sex": [sex],
    "age": [age],
    "address": [address],
    "famsize": [famsize],
    "Pstatus": [Pstatus],
    "Medu": [Medu],
    "Fedu": [Fedu],
    "Mjob": [Mjob],
    "Fjob": [Fjob],
    "reason": [reason],
    "guardian": [guardian],
    "traveltime": [traveltime],
    "studytime": [studytime],
    "failures": [failures],
    "schoolsup": [schoolsup],
    "famsup": [famsup],
    "paid": [paid],
    "activities": [activities],
    "nursery": [nursery],
    "higher": [higher],
    "internet": [internet],
    "romantic": [romantic],
    "famrel": [famrel],
    "freetime": [freetime],
    "goout": [goout],
    "Dalc": [Dalc],
    "Walc": [Walc],
    "health": [health],
    "absences": [absences],
    "G1": [G1],
    "G2": [G2]
})

st.divider()

if st.button("Predict Student Performance"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.success("Prediction: Pass")
        st.write(f"Pass Confidence: {probability[1] * 100:.2f}%")
        st.info("The student is predicted to be on a positive academic path.")
    else:
        st.error("Prediction: At Risk")
        st.write(f"Risk Confidence: {probability[0] * 100:.2f}%")
        st.warning("The student may need additional academic support, attendance monitoring, and focused revision planning.")

st.divider()

st.subheader("About this system")
st.write("""
The model was trained using the Student Performance Dataset. The final model uses previous grades,
study-related features, family background, and lifestyle indicators to support academic risk prediction.
""")