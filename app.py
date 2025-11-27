import streamlit as st
import joblib
import numpy as np

# Load model & encoder
model = joblib.load('revenue_model.pkl')
le = joblib.load('day_encoder.pkl')

st.title("🏪 Local Business Revenue Predictor")
st.markdown("AI tool for cafes, salons & shops to forecast daily revenue")

day = st.selectbox("Day of Week", ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
temp = st.slider("Temperature (°C)", 10, 40, 25)
event = st.checkbox("Local Event Today?")

if st.button("Predict Revenue"):
    day_enc = le.transform([day])[0]
    event_flag = 1 if event else 0
    prediction = model.predict([[day_enc, temp, event_flag]])[0]
    st.success(f"💡 Predicted Revenue: **${prediction:.0f}**")
    st.balloons()