import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("house_price_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("House Price Predictor")

bedrooms = st.number_input("Bedrooms", min_value=0, step=1)
bathrooms = st.number_input("Bathrooms", min_value=0, step=1)
car_spaces = st.number_input("Car Spaces", min_value=0, step=1)
land_size = st.number_input("Land Size (sqm)", min_value=0.0)
total_rooms = bedrooms + bathrooms

property_type = st.selectbox("Property Type", ["H", "T", "U"])
suburb = st.selectbox("Suburb", ["Burwood", "Clayton", "Doncaster"])

if st.button("Predict"):
    # One-hot encoding for property type
    property_type_H = 1 if property_type == "H" else 0
    property_type_T = 1 if property_type == "T" else 0
    property_type_U = 1 if property_type == "U" else 0

    # One-hot encoding for suburb
    suburb_burwood = 1 if suburb == "Burwood" else 0
    suburb_clayton = 1 if suburb == "Clayton" else 0
    suburb_doncaster = 1 if suburb == "Doncaster" else 0

    # Build feature vector in same order as training
    numeric = np.array([[bedrooms, bathrooms, car_spaces, land_size, total_rooms]])
    numeric_scaled = scaler.transform(numeric)
    
    features = np.concatenate([
        numeric_scaled[0],   # scaled numeric features
        [property_type_H, property_type_T, property_type_U,
         suburb_burwood, suburb_clayton, suburb_doncaster]
    ]).reshape(1, -1)

    # Make prediction
    prediction = model.predict(features)
    st.write(f"Predicted House Price: ${prediction[0]:,.2f}")
