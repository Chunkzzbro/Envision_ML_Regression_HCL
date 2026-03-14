import streamlit as st
import requests
import json

st.set_page_config(page_title="Rossmann Sales Forecast", layout="wide")
st.title("Rossmann Store Sales Prediction")

API_URL = "http://localhost:8000"

col1, col2 = st.columns(2)
with col1:
    st.subheader("Store Information")
    store = st.number_input("Store ID", 1, 1115, 1)
    store_type = st.selectbox("Store Type", [1,2,3,4], index=2)
    assortment = st.selectbox("Assortment", [1,2,3], index=0)
    comp_dist = st.number_input("Competition Distance (m)", 0.0, 100000.0, 1270.0)

with col2:
    st.subheader("Date & Promotion")
    day_of_week = st.slider("Day of Week", 1, 7, 5)
    month = st.slider("Month", 1, 12, 7)
    year = st.number_input("Year", 2013, 2025, 2015)
    promo = st.selectbox("Promo Active?", [0, 1], index=1)
    state_holiday = st.selectbox("State Holiday", [0, 1, 2, 3], index=0)

if st.button("Predict Sales", type="primary"):
    payload = {
        "Store": store, "DayOfWeek": day_of_week, "Open": 1, "Promo": promo,
        "StateHoliday": state_holiday, "SchoolHoliday": 0, "StoreType": store_type,
        "Assortment": assortment, "CompetitionDistance": comp_dist,
        "CompetitionOpenSinceMonth": 9, "CompetitionOpenSinceYear": 2008,
        "Promo2": 0, "Promo2SinceWeek": 0, "Promo2SinceYear": 0,
        "Year": year, "Month": month, "Day": 15, "WeekOfYear": month * 4,
        "IsWeekend": 1 if day_of_week >= 6 else 0, "IsMonthStart": 0, "IsMonthEnd": 0,
        "Promo2Active": 0, "PromoCombo": promo, "CompetitionOpen": 82,
        "CompetitionDistanceLog": 7.15,
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        if resp.status_code == 200:
            result = resp.json()
            st.success(f"Predicted Sales: **{result['prediction']:,.2f}**")
        else:
            st.error(f"API error: {resp.text}")
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to API. Start it with: uvicorn api.app:app --reload")

st.markdown("---")
st.caption("Rossmann Sales Forecasting ML Pipeline | HCL Hackathon")
