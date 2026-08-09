import streamlit as st
import pandas as pd
import joblib


# -------------------------
# Load model
# -------------------------

model = joblib.load("salary_model.pkl")


# -------------------------
# Page configuration
# -------------------------

st.set_page_config(
    page_title="Salary Prediction",
    page_icon="💰",
    layout="centered"
)


# -------------------------
# Title
# -------------------------

st.title("💰 Salary Prediction")

st.write(
    "Enter the employee information below to predict the expected salary."
)


# -------------------------
# Input fields
# -------------------------

age = st.number_input(
    "Age",
    min_value=18,
    max_value=80,
    value=30
)

experience = st.number_input(
    "Years of Experience",
    min_value=0,
    max_value=50,
    value=5
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

education = st.selectbox(
    "Education Level",
    [
        
        "Bachelor's",
        "Master's",
        "PhD"
    ]
)


# -------------------------
# Prediction
# -------------------------

if st.button("Predict Salary"):

    input_data = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "Education Level": [education],
        "Years of Experience": [experience]
    })

    prediction = model.predict(input_data)[0]

    st.success(
        f"### Estimated Salary: ${prediction:,.2f}"
    )