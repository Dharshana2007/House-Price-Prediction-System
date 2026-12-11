
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("house_price_model.pkl")

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Application heading
st.title("🏠 House Price Prediction System")

st.write(
    "Enter property details to estimate the house price "
    "using Machine Learning."
)

st.divider()

# Property input fields
st.subheader("Property Details")

CRIM = st.number_input("Crime Rate", min_value=0.0, value=0.1)
ZN = st.number_input("Residential Land Zone", min_value=0.0, value=0.0)
INDUS = st.number_input("Non-Retail Business Area", min_value=0.0, value=5.0)
CHAS = st.selectbox("Charles River Location", [0, 1])
NOX = st.number_input("Nitric Oxide Concentration", min_value=0.0, value=0.5)
RM = st.number_input("Average Number of Rooms", min_value=1.0, value=6.0)
AGE = st.number_input("Building Age Percentage", min_value=0.0, max_value=100.0, value=50.0)
DIS = st.number_input("Distance to Employment Centres", min_value=0.0, value=4.0)
RAD = st.number_input("Highway Accessibility Index", min_value=0, value=4)
TAX = st.number_input("Property Tax Rate", min_value=0, value=300)
PTRATIO = st.number_input("Pupil Teacher Ratio", min_value=0.0, value=18.0)
B = st.number_input("B Feature", min_value=0.0, value=350.0)
LSTAT = st.number_input("Lower Status Population Percentage", min_value=0.0, value=10.0)

# Prediction button
if st.button("Predict House Price"):

    input_data = pd.DataFrame([[
        CRIM, ZN, INDUS, CHAS, NOX, RM, AGE,
        DIS, RAD, TAX, PTRATIO, B, LSTAT
    ]], columns=[
        "crim", "zn", "indus", "chas", "nox", "rm",
        "age", "dis", "rad", "tax", "ptratio", "b", "lstat"
    ])

    prediction = model.predict(input_data)

    st.success("Prediction completed successfully!")

    st.subheader("Estimated House Price")

    st.metric(
        label="Predicted Price",
        value=f"${prediction[0] * 1000:,.2f}"
    )

    st.info("This is an educational estimate, not a real property valuation.")
