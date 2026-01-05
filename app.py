import streamlit as st
import pandas as pd
import joblib

# Load dataset and trained model
def load_data():
    df = pd.read_csv("co2_emissions.csv")
    return df
@st.cache_resource
def load_model():
    return joblib.load("rf_co2_model.pkl")
df = load_data()
model = load_model()


st.title("CO2 Emissions Prediction App")
st.write("Predict CO₂ emissions (g/km) based on car engine and fuel details.")

# User Inputs 
col1, col2 = st.columns(2)

with col1:
    engine_size = st.number_input("Engine Size (Liters)", min_value=0.0, step=0.1, value=2.0)
    cylinders = st.number_input("Cylinders", min_value=1, max_value=16, step=1, value=4)
    fuel_city = st.number_input("Fuel Consumption - City (L/100km)", min_value=0.0, step=0.1, value=10.0)
    fuel_hwy = st.number_input("Fuel Consumption - Highway (L/100km)", min_value=0.0, step=0.1, value=7.0)

with col2:
    fuel_comb_l = st.number_input("Fuel Consumption - Combined (L/100km)", min_value=0.0, step=0.1, value=8.5)
    fuel_comb_mpg = st.number_input("Fuel Consumption - Combined (mpg)", min_value=0, step=1, value=30)

# Dropdowns
makes = df["make"].unique().tolist()
make = st.selectbox("Make", makes)

# Filter models based on selected make
filtered_models = df[df["make"] == make]["model"].unique().tolist()
model_name = st.selectbox("Model", filtered_models)

vehicle_classes = df["vehicle_class"].unique().tolist()
vehicle_class = st.selectbox("Vehicle Class", vehicle_classes)

transmissions = df["transmission"].unique().tolist()
transmission = st.selectbox("Transmission", transmissions)

fuel_types = df["fuel_type"].unique().tolist()
fuel_type = st.selectbox("Fuel Type", fuel_types)

# Prediction 
if st.button("Predict CO₂ Emissions"):
    input_data = pd.DataFrame([{
        "make": make,
        "model": model_name,
        "vehicle_class": vehicle_class,
        "engine_size": engine_size,
        "cylinders": cylinders,
        "transmission": transmission,
        "fuel_type": fuel_type,
        "fuel_consumption_city": fuel_city,
        "fuel_consumption_hwy": fuel_hwy,
        "fuel_consumption_comb(l/100km)": fuel_comb_l,
        "fuel_consumption_comb(mpg)": fuel_comb_mpg
    }])

    prediction = model.predict(input_data)[0]
    st.success(f"Estimated CO₂ Emissions: {prediction:.2f} g/km")
