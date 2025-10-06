import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load the model and scaler
model = joblib.load('pred_model.pkl')
scaler = joblib.load('standard.pkl')

# Define the prediction function
def predict_price(Age, Diabetes, BloodPressureProblems, AnyTransplants, AnyChronicDiseases, Height, Weight, KnownAllergies, HistoryOfCancerInFamily, NumberOfMajorSurgeries):
    input_data = pd.DataFrame([[Age, Diabetes, BloodPressureProblems, AnyTransplants, AnyChronicDiseases, Height, Weight, KnownAllergies, HistoryOfCancerInFamily, NumberOfMajorSurgeries]], 
                              columns=['Age', 'Diabetes', 'BloodPressureProblems', 'AnyTransplants', 'AnyChronicDiseases', 'Height', 'Weight', 'KnownAllergies', 'HistoryOfCancerInFamily', 'NumberOfMajorSurgeries'])
    input_data_scaled = scaler.transform(input_data)
    prediction = model.predict(input_data_scaled)
    return f'Predicted Medical Cost: ₹{prediction[0]:.0f}'

# Streamlit app
st.set_page_config(page_title="Medical Cost Predictor", page_icon="💊", layout="centered")
st.title("📈 Medical Cost Predictor")
st.write("Enter the following details to predict your medical costs:")

# Input fields
Age = st.number_input("Age", min_value=0)
Diabetes = st.number_input("Diabetes", min_value=0)
BloodPressureProblems = st.number_input("Blood Pressure Problems", min_value=0)
AnyTransplants = st.number_input("Any Transplants", min_value=0)
AnyChronicDiseases = st.number_input("Any Chronic Diseases", min_value=0)
Height = st.number_input("Height (cm)", min_value=0)
Weight = st.number_input("Weight (kg)", min_value=0)
KnownAllergies = st.number_input("Known Allergies", min_value=0)
HistoryOfCancerInFamily = st.number_input("History of Cancer in Family", min_value=0)
NumberOfMajorSurgeries = st.number_input("Number of Major Surgeries", min_value=0)

# Predict button
if st.button("Predict"):
    result = predict_price(Age, Diabetes, BloodPressureProblems, AnyTransplants, AnyChronicDiseases, Height, Weight, KnownAllergies, HistoryOfCancerInFamily, NumberOfMajorSurgeries)
    st.success(result)
