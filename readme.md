# Sistem Prediksi Risiko Penyakit Jantung Menggunakan Artificial Neural Network (ANN)

## Deskripsi Proyek
Proyek ini bertujuan untuk membangun sebuah sistem prediksi risiko penyakit jantung berbasis web dengan memanfaatkan algoritma **Artificial Neural Network (ANN)**. Sistem ini dirancang untuk membantu proses deteksi dini penyakit jantung berdasarkan data medis pasien secara cepat dan akurat.

Model ANN dilatih menggunakan dataset penyakit jantung dari **Kaggle** dan kemudian diintegrasikan ke dalam aplikasi web menggunakan **Streamlit**, sehingga dapat diakses secara interaktif oleh pengguna.

---

## Tujuan
- Membangun model prediksi penyakit jantung berbasis ANN
- Mengimplementasikan model ke dalam aplikasi web
- Menyediakan sistem prediksi yang mudah digunakan oleh pengguna non-teknis
- Mendukung deteksi dini risiko penyakit jantung

---

## Dataset
Dataset yang digunakan berasal dari Kaggle:

**Heart Disease Dataset**  
Jumlah data: ±300 data pasien  
Jumlah fitur: 13 fitur + 1 target  

Contoh fitur:
- Age (Umur)
- Sex (Jenis Kelamin)
- Chest Pain Type (cp)
- Resting Blood Pressure (trestbps)
- Cholesterol (chol)
- Fasting Blood Sugar (fbs)
- Resting ECG (restecg)
- Maximum Heart Rate (thalach)
- Exercise Induced Angina (exang)
- Oldpeak
- Slope
- CA
- Thal  

Target:
- `0` : Tidak memiliki penyakit jantung
- `1` : Memiliki penyakit jantung

---

## Metodologi
Penelitian ini mengikuti tahapan **Machine Learning Workflow**, yaitu:
1. Problem Definition
2. Data Collection
3. Data Preprocessing
4. Modeling (ANN)
5. Evaluation
6. Deployment

---

## Preprocessing Data
Tahapan preprocessing yang dilakukan:
- Penanganan missing values
- Encoding data kategorikal
- Normalisasi data numerik menggunakan scaler
- Pembagian data latih dan data uji

---

## Model
- Algoritma: Artificial Neural Network (ANN)
- Framework: TensorFlow & Keras
- Aktivasi hidden layer: ReLU
- Aktivasi output layer: Sigmoid
- Loss function: Binary Crossentropy
- Optimizer: Adam

Model disimpan dalam format:
- `.h5` (model ANN)
- `.pkl` (scaler)

---

## Evaluasi Model
Evaluasi model dilakukan menggunakan:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Model menunjukkan performa yang cukup baik dalam mengklasifikasikan risiko penyakit jantung.

---

## Implementasi Sistem
Model ANN yang telah dilatih diintegrasikan ke dalam aplikasi web menggunakan **Streamlit**.  
Pengguna dapat:
- Menginput data pasien
- Melihat hasil prediksi risiko penyakit jantung
- Melihat nilai probabilitas hasil prediksi

Aplikasi dapat dijalankan secara lokal maupun di-deploy secara online.

---

