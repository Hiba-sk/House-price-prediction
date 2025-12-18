import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("E:\HIba\Python_files\ML_Projects\house_model.pkl")

st.title("🏠 Simple House Price Predictor")

# User input
area = st.number_input("Enter house area (sq ft):", min_value=500, max_value=5000, step=100)
bedrooms = st.slider("Number of bedrooms:", 1, 5, 3)

# Prepare features
features = np.array([[area, bedrooms]])

# Predict
if st.button("Predict Price"):
    prediction = model.predict(features)[0]
    st.success(f"Estimated Price: ${prediction:,.2f}")
