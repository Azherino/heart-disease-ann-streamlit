import streamlit as st
import numpy as np
import joblib  # Digunakan untuk load model dan scaler
import sklearn

# Load model dan scaler
try:
    model = joblib.load("heart97_model.pkl")  # Ganti dengan nama model kamu
    scaler = joblib.load("scaler.pkl")
except Exception as e:
    st.error(f"Error loading model or scaler: {e}")
    st.stop()

# Judul Aplikasi
st.title("Prediksi Risiko Penyakit Jantung")

# Input user
age = st.number_input("Umur", min_value=0)
sex = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
cp = st.selectbox("Tipe Nyeri Dada (Chest Pain Type)", [0, 1, 2, 3])
trestbps = st.number_input("Tekanan Darah Istirahat (mm Hg)")
chol = st.number_input("Kolesterol (mg/dl)")
fbs = st.selectbox("Gula Darah Puasa > 120 mg/dl", [0, 1])
restecg = st.selectbox("Hasil EKG Istirahat", [0, 1, 2])
thalach = st.number_input("Detak Jantung Maksimum")
exang = st.selectbox("Angina Induksi Olahraga", [0, 1])
oldpeak = st.number_input("Oldpeak")
slope = st.selectbox("Kemiringan ST", [0, 1, 2])
ca = st.selectbox("Jumlah Pembuluh Besar (CA)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia", [0, 1, 2, 3])

if st.button("Prediksi"):

    # Ubah input ke array
    input_data = np.array([[age, 
                            1 if sex == "Laki-laki" else 0,
                            cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]])

    # Normalisasi input
    input_scaled = scaler.transform(input_data)

    # Prediksi
    prediction = model.predict_proba(input_scaled)[0][1]  # probabilitas positif (penyakit)

    # Hasil
    if prediction < 0.5:
        st.success(f"✅ Tidak beresiko penyakit jantung (Probabilitas: {prediction:.2f})")
    elif prediction < 0.6:
        st.warning(f"⚠️ Resiko rendah penyakit jantung (Probabilitas: {prediction:.2f})")
    else:
        st.error(f"⚠️ Resiko tinggi penyakit jantung (Probabilitas: {prediction:.2f})")

    
