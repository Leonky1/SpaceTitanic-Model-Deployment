import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load preprocessor and model
scaler = joblib.load(Path(__file__).parent/"artifacts/preprocessor.pkl")
model  = joblib.load(Path(__file__).parent/"artifacts/model.pkl")

st.title("ASG 04 MD - Ferdi Tan Leonardy - Spaceship Titanic Model Deployment")

with st.form("input_form"):
    st.write("### Data Penumpang")
    col1, col2 = st.columns(2)
    
    with col1:
        hp = st.selectbox("Home Planet", ["Earth", "Europa", "Mars"])
        cs = st.selectbox("CryoSleep", [False, True])
        dest = st.selectbox("Destination", ["TRAPPIST-1e", "PSO J318.5-22", "55 Cancri e"])
        age = st.number_input("Age", 0, 100, 25)
        vip = st.selectbox("VIP", [False, True])
        rs = st.number_input("Room Service", 0.0, 10000.0, 0.0)
        fc = st.number_input("Food Court", 0.0, 10000.0, 0.0)

    with col2:
        sm = st.number_input("Shopping Mall", 0.0, 10000.0, 0.0)
        spa = st.number_input("Spa", 0.0, 10000.0, 0.0)
        vrd = st.number_input("VR Deck", 0.0, 10000.0, 0.0)
        group = st.number_input("Group ID", 0, 9999, 1000)
        deck = st.selectbox("Deck", ["A", "B", "C", "D", "E", "F", "G", "T"])
        side = st.selectbox("Side (P/S)", ["P", "S"])
    
    submitted = st.form_submit_button("Predict Transported Status")

if submitted:
    # Mapping sesuai pre_processing.py
    m_hp = {'Earth': 0, 'Europa': 1, 'Mars': 2}
    m_dest = {'TRAPPIST-1e': 0, 'PSO J318.5-22': 1, '55 Cancri e': 2}
    m_deck = {'A':0, 'B':1, 'C':2, 'D':3, 'E':4, 'F':5, 'G':6, 'T':7}
    m_side = {'P': 0, 'S': 1}

    data = pd.DataFrame([[
        m_hp[hp], int(cs), m_dest[dest], age, int(vip),
        rs, fc, sm, spa, vrd, group, m_deck[deck], m_side[side]
    ]], columns=['HomePlanet', 'CryoSleep', 'Destination', 'Age', 'VIP', 
                'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 
                'Group', 'Deck', 'Side'])

    # Scale dan Prediksi
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)
    
    res = "Transported" if prediction[0] == 1 else "Not Transported"
    st.success(f"Hasil Prediksi: **{res}**")
