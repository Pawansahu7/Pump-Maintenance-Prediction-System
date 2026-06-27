import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("pump_model.pkl", "rb") as f:
    model = pickle.load(f)

# Page configuration
st.set_page_config(
    page_title="Pump Maintenance Prediction",
    page_icon="⚙️",
    layout="centered"
)

st.title("⚙️ Pump Maintenance Prediction System")
st.markdown("Enter pump operating parameters to predict whether maintenance is required.")

st.divider()

# Input fields
temperature = st.number_input(
    "Temperature (°C)",
    min_value=0.0,
    value=50.0
)

vibration = st.number_input(
    "Vibration",
    min_value=0.0,
    value=5.0
)

pressure = st.number_input(
    "Pressure",
    min_value=0.0,
    value=100.0
)

flow_rate = st.number_input(
    "Flow Rate",
    min_value=0.0,
    value=50.0
)

rpm = st.number_input(
    "RPM",
    min_value=0,
    value=1500
)

operational_hours = st.number_input(
    "Operational Hours",
    min_value=0,
    value=1000
)

st.divider()

if st.button("Predict Maintenance Status"):

    input_data = pd.DataFrame(
        [[
            temperature,
            vibration,
            pressure,
            flow_rate,
            rpm,
            operational_hours
        ]],
        columns=[
            "Temperature",
            "Vibration",
            "Pressure",
            "Flow_Rate",
            "RPM",
            "Operational_Hours"
        ]
    )

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("🚨 Maintenance Required")
        st.write("The pump is at high risk and should be inspected.")
    else:
        st.success("✅ Pump Operating Normally")
        st.write("No immediate maintenance is required.")

    # Probability (if model supports it)
    try:
        probability = model.predict_proba(input_data)[0]

        st.subheader("Prediction Confidence")

        st.write(
            f"Normal Operation: **{probability[0]*100:.2f}%**"
        )
        st.write(
            f"Maintenance Required: **{probability[1]*100:.2f}%**"
        )

    except:
        pass