import streamlit as st
import numpy as np
import joblib  # Digunakan untuk load model dan scaler
import sklearn

# 1. Konfigurasi Halaman (Wide Layout & Custom Title)
st.set_page_config(
    page_title="CardioANN - Prediksi Risiko Penyakit Jantung",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS Modern & Premium (Theme & Widgets)
st.markdown("""
<style>
    /* Styling global */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Background and containers */
    .stApp {
        background: linear-gradient(135deg, #090d16 0%, #0d1527 50%, #060b13 100%);
        color: #f8fafc;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0b0f19 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
    }
    
    /* Header card */
    .header-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.4) 0%, rgba(15, 23, 42, 0.4) 100%);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 20px;
        padding: 32px;
        margin-bottom: 30px;
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    .header-title {
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.05em;
        margin-bottom: 12px;
    }
    
    .header-subtitle {
        color: #94a3b8;
        font-size: 1.15rem;
        font-weight: 400;
        max-width: 800px;
        margin: 0 auto;
    }
    
    /* Card panel untuk input */
    .input-section-card {
        background: rgba(15, 23, 42, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
    }

    /* Tabs styling */
    button[data-baseweb="tab"] {
        color: #64748b !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        background-color: transparent !important;
        border: none !important;
        padding: 14px 28px !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        border-radius: 8px 8px 0 0 !important;
    }
    
    button[data-baseweb="tab"]:hover {
        color: #f8fafc !important;
    }
    
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #38bdf8 !important;
        border-bottom: 3px solid #38bdf8 !important;
        background: rgba(56, 189, 248, 0.05) !important;
    }
    
    /* Predict Button Styling */
    div.stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 1.25rem !important;
        letter-spacing: -0.02em;
        padding: 16px 32px !important;
        border-radius: 14px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        width: 100% !important;
        box-shadow: 0 10px 25px rgba(29, 78, 216, 0.3) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        margin-top: 20px;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 15px 30px rgba(29, 78, 216, 0.5) !important;
        background: linear-gradient(135deg, #60a5fa 0%, #2563eb 100%) !important;
        border-color: rgba(255, 255, 255, 0.2) !important;
    }
    
    div.stButton > button:active {
        transform: translateY(0px) !important;
    }

    /* Results card styling */
    .result-card {
        padding: 36px;
        border-radius: 24px;
        margin-top: 30px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        text-align: center;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.4);
        animation: fadeInUp 0.6s ease-out;
    }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .result-card.safe {
        background: linear-gradient(180deg, rgba(16, 185, 129, 0.08) 0%, rgba(16, 185, 129, 0.02) 100%);
        border-color: rgba(16, 185, 129, 0.25);
        box-shadow: 0 20px 50px rgba(16, 185, 129, 0.08);
    }
    
    .result-card.warning {
        background: linear-gradient(180deg, rgba(245, 158, 11, 0.08) 0%, rgba(245, 158, 11, 0.02) 100%);
        border-color: rgba(245, 158, 11, 0.25);
        box-shadow: 0 20px 50px rgba(245, 158, 11, 0.08);
    }
    
    .result-card.danger {
        background: linear-gradient(180deg, rgba(239, 68, 68, 0.08) 0%, rgba(239, 68, 68, 0.02) 100%);
        border-color: rgba(239, 68, 68, 0.25);
        box-shadow: 0 20px 50px rgba(239, 68, 68, 0.08);
    }

    .result-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin-bottom: 8px;
    }
    
    .result-title.safe { color: #10b981; }
    .result-title.warning { color: #f59e0b; }
    .result-title.danger { color: #ef4444; }
    
    .result-prob-label {
        font-size: 1rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 600;
        margin-top: 15px;
    }

    .result-prob {
        font-size: 4rem;
        font-weight: 900;
        letter-spacing: -0.05em;
        margin: 5px 0 20px 0;
        line-height: 1;
    }
    
    .result-prob.safe {
        background: linear-gradient(90deg, #10b981 0%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .result-prob.warning {
        background: linear-gradient(90deg, #f59e0b 0%, #fbbf24 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .result-prob.danger {
        background: linear-gradient(90deg, #ef4444 0%, #f87171 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .progress-track {
        background: rgba(255, 255, 255, 0.04);
        border-radius: 99px;
        height: 14px;
        overflow: hidden;
        margin: 15px auto;
        width: 70%;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .progress-bar {
        height: 100%;
        border-radius: 99px;
        transition: width 1.2s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .progress-bar.safe { background: linear-gradient(90deg, #059669, #34d399); }
    .progress-bar.warning { background: linear-gradient(90deg, #d97706, #fbbf24); }
    .progress-bar.danger { background: linear-gradient(90deg, #dc2626, #f87171); }

    .recommendations-box {
        background: rgba(11, 15, 25, 0.6);
        border-radius: 16px;
        padding: 24px;
        margin-top: 25px;
        text-align: left;
        border: 1px solid rgba(255, 255, 255, 0.04);
        max-width: 800px;
        margin-left: auto;
        margin-right: auto;
    }
    
    .recommendations-title {
        font-weight: 700;
        font-size: 1.15rem;
        margin-bottom: 12px;
        color: #f8fafc;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    .recommend-item {
        color: #cbd5e1;
        font-size: 0.95rem;
        margin-bottom: 8px;
        line-height: 1.5;
        padding-left: 12px;
        position: relative;
    }
    .recommend-item::before {
        content: "•";
        color: #38bdf8;
        font-weight: bold;
        display: inline-block; 
        width: 1em;
        margin-left: -1em;
    }
    
    /* Info-card untuk sidebar */
    .sidebar-info-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)

# 3. Load model dan scaler dengan error handling premium
@st.cache_resource
def load_assets():
    try:
        model = joblib.load("heart97_model.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, scaler, "success"
    except Exception as e:
        return None, None, str(e)

model, scaler, load_status = load_assets()

# 4. Panel Samping (Sidebar)
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #38bdf8; font-weight: 800; margin-bottom: 5px;'>❤️ CardioANN</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #64748b; font-size: 0.85rem; margin-bottom: 25px;'>Sistem Deteksi Risiko Jantung v2.0</p>", unsafe_allow_html=True)
    
    st.markdown("### 📊 Status Sistem")
    if load_status == "success":
        st.markdown("""
        <div class="sidebar-info-card">
            <span style="color: #10b981; font-weight: 700;">● Model Ready</span><br>
            <span style="color: #94a3b8; font-size: 0.85rem;">Neural Network (ANN) loaded.</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="sidebar-info-card" style="border-color: #ef4444;">
            <span style="color: #ef4444; font-weight: 700;">● Error</span><br>
            <span style="color: #94a3b8; font-size: 0.85rem;">{load_status}</span>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    st.markdown("### 🧠 Deskripsi Model")
    st.markdown("""
    <div class="sidebar-info-card">
        <p style="font-size: 0.85rem; color: #cbd5e1; margin-bottom: 0;">
            Menggunakan model <b>Artificial Neural Network (ANN)</b> yang dilatih dengan dataset klinis pasien untuk mengukur tingkat kemungkinan/probabilitas risiko penyakit jantung koroner secara dini.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### ℹ️ Petunjuk Penggunaan")
    st.markdown("""
    <div class="sidebar-info-card" style="margin-bottom: 0;">
        <ol style="font-size: 0.85rem; color: #cbd5e1; padding-left: 15px; margin-bottom: 0;">
            <li>Lengkapi data diri pasien pada <b>Tab 1</b>.</li>
            <li>Input kondisi fisik & gejala pada <b>Tab 2</b>.</li>
            <li>Lengkapi hasil laboratorium pada <b>Tab 3</b>.</li>
            <li>Klik tombol <b>Prediksi Risiko Jantung</b> di bagian bawah.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

# 5. Header Utama (Hero Section)
st.markdown("""
<div class="header-container">
    <div class="header-title">PREDIKSI RISIKO PENYAKIT JANTUNG</div>
    <div class="header-subtitle">
        Masukkan data medis pasien di bawah ini untuk menganalisis kemungkinan risiko penyakit jantung menggunakan teknologi Artificial Neural Network yang akurat.
    </div>
</div>
""", unsafe_allow_html=True)

# 6. Desain Form dengan Susunan Tabs & Grid Kolom
# Membagi 13 Parameter Input ke dalam 3 Tab Logis
tab1, tab2, tab3 = st.tabs([
    "👤 1. Profil Pasien", 
    "🩺 2. Pemeriksaan Fisik", 
    "🧪 3. Hasil Tes & Laboratorium"
])

with tab1:
    st.markdown("<div class='input-section-card'>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Umur Pasien (Tahun)", min_value=1, max_value=120, value=45, step=1, help="Masukkan umur pasien saat ini.")
    
    with col2:
        sex = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"], help="Pilih jenis kelamin biologis pasien.")
        
    with col3:
        thal_selected = st.selectbox(
            "Kondisi Thalassemia (Thal)",
            ["0: Normal", "1: Fixed Defect (Cacat Permanen)", "2: Reversible Defect (Cacat Reversibel)", "3: Severe/Other Defect"],
            help="Hasil tes pencitraan thalium darah."
        )
    st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    st.markdown("<div class='input-section-card'>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    
    with col1:
        trestbps = st.number_input("Tekanan Darah Istirahat (trestbps - mm Hg)", min_value=50, max_value=250, value=120, step=1, help="Tekanan darah sistolik saat pasien beristirahat di rumah sakit.")
        chol = st.number_input("Tingkat Kolesterol Serum (chol - mg/dl)", min_value=100, max_value=600, value=200, step=1, help="Kandungan kolesterol dalam serum darah pasien.")
        
    with col2:
        thalach = st.number_input("Detak Jantung Maksimum (thalach)", min_value=50, max_value=250, value=150, step=1, help="Detak jantung maksimum yang dicapai pasien saat tes fisik.")
        exang_selected = st.selectbox(
            "Angina yang Diinduksi Olahraga (exang)",
            ["0: Tidak (Tidak ada nyeri dada saat beraktivitas)", "1: Ya (Mengalami nyeri dada saat beraktivitas)"],
            help="Apakah pasien merasakan nyeri dada setelah melakukan latihan fisik?"
        )
    st.markdown("</div>", unsafe_allow_html=True)

with tab3:
    st.markdown("<div class='input-section-card'>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    
    with col1:
        cp_selected = st.selectbox(
            "Tipe Nyeri Dada (Chest Pain Type - cp)",
            [
                "0: Typical Angina (Nyeri dada khas jantung)",
                "1: Atypical Angina (Nyeri dada tidak khas)",
                "2: Non-anginal Pain (Bukan nyeri jantung)",
                "3: Asymptomatic (Tanpa gejala klinis)"
            ],
            help="Karakteristik rasa sakit atau ketidaknyamanan yang dirasakan di dada."
        )
        fbs_selected = st.selectbox(
            "Gula Darah Puasa > 120 mg/dl (fbs)",
            ["0: Tidak (Kadar gula darah puasa <= 120 mg/dl)", "1: Ya (Kadar gula darah puasa > 120 mg/dl)"],
            help="Apakah kadar gula darah puasa pasien melebihi 120 mg/dl?"
        )
        restecg_selected = st.selectbox(
            "Hasil EKG Istirahat (restecg)",
            [
                "0: Normal",
                "1: Memiliki Abormalitas Gelombang ST-T",
                "2: Menunjukkan Hipertrofi Ventrikel Kiri"
            ],
            help="Hasil elektrokardiografi saat pasien beristirahat."
        )
        
    with col2:
        oldpeak = st.number_input("Depresi ST akibat Olahraga (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1, help="Depresi ST yang diinduksi oleh latihan relatif terhadap istirahat.")
        slope_selected = st.selectbox(
            "Kemiringan Segmen ST Puncak (slope)",
            [
                "0: Upsloping (Kemiringan naik)",
                "1: Flat (Datar)",
                "2: Downsloping (Kemiringan turun)"
            ],
            help="Kemiringan segmen ST latihan puncak."
        )
        ca = st.selectbox(
            "Jumlah Pembuluh Darah Utama Berwarna (ca)",
            [0, 1, 2, 3],
            help="Jumlah pembuluh darah utama (0-3) yang diwarnai dengan fluoroskopi."
        )
    st.markdown("</div>", unsafe_allow_html=True)

# 7. Ekstraksi Nilai Numeric untuk Model Prediksi
cp = int(cp_selected[0])
fbs = int(fbs_selected[0])
restecg = int(restecg_selected[0])
exang = int(exang_selected[0])
slope = int(slope_selected[0])
thal = int(thal_selected[0])

# 8. Tombol Prediksi & Logika Keluaran
if st.button("❤️ Analisis Risiko Penyakit Jantung"):
    # Memproses data masukan ke dalam array numpy
    input_data = np.array([[
        age, 
        1 if sex == "Laki-laki" else 0,
        cp, trestbps, chol, fbs, restecg,
        thalach, exang, oldpeak, slope, ca, thal
    ]])

    try:
        # Normalisasi input menggunakan Scaler yang telah dilatih
        input_scaled = scaler.transform(input_data)

        # Melakukan prediksi probabilitas positif (sakit jantung)
        prediction = model.predict_proba(input_scaled)[0][1]
        
        # Konversi probabilitas ke persentase
        risk_percentage = int(prediction * 100)
        
        # Penentuan visualisasi hasil berdasarkan ambang batas risiko
        if prediction < 0.5:
            # RISIKO RENDAH / AMAN
            status_class = "safe"
            status_text = "RENDAH (NORMAL)"
            status_desc = "Hasil analisis ANN menunjukkan bahwa pasien saat ini memiliki probabilitas risiko penyakit jantung yang rendah. Kondisi jantung berada dalam rentang normal."
            recommendations = [
                "Pertahankan pola makan bergizi seimbang rendah lemak jenuh dan tinggi serat.",
                "Lakukan aktivitas fisik/olahraga secara rutin minimal 150 menit per minggu.",
                "Hindari paparan asap rokok dan kelola stres dengan baik.",
                "Lakukan pemeriksaan kesehatan/check-up rutin secara berkala."
            ]
        elif prediction < 0.6:
            # RISIKO SEDANG / WASPADA
            status_class = "warning"
            status_text = "SEDANG (WASPADA)"
            status_desc = "Hasil analisis ANN menunjukkan tingkat risiko sedang. Pasien disarankan untuk mulai memperhatikan pola hidup dan berkonsultasi dengan dokter untuk tindakan preventif."
            recommendations = [
                "Batasi konsumsi makanan olahan, garam, serta makanan tinggi kolesterol.",
                "Lakukan pemantauan mandiri terhadap tekanan darah dan gula darah secara rutin.",
                "Jadwalkan konsultasi dengan praktisi kesehatan atau dokter keluarga Anda.",
                "Tingkatkan kualitas tidur dan kurangi konsumsi kafein berlebih."
            ]
        else:
            # RISIKO TINGGI / BAHAYA
            status_class = "danger"
            status_text = "TINGGI (BAHAYA)"
            status_desc = "PENTING: Model ANN memprediksi adanya kecenderungan risiko penyakit jantung yang tinggi pada pasien. Sangat direkomendasikan untuk segera melakukan konsultasi medis lanjutan."
            recommendations = [
                "Segera jadwalkan janji temu dengan Dokter Spesialis Jantung (Kardiolog) untuk pemeriksaan komprehensif.",
                "Hindari aktivitas fisik yang terlalu berat atau mendadak sebelum berkonsultasi dengan dokter.",
                "Ikuti anjuran pengobatan medis yang mungkin sudah diberikan sebelumnya dengan disiplin.",
                "Pastikan keluarga atau pendamping terdekat mengetahui kondisi ini untuk tindakan darurat jika diperlukan."
            ]

        # Menampilkan Card Hasil Prediksi Premium
        st.markdown(f"""
        <div class="result-card {status_class}">
            <div class="result-title {status_class}">RISIKO PENYAKIT JANTUNG: {status_text}</div>
            <div class="result-prob-label">Probabilitas Analisis ANN</div>
            <div class="result-prob {status_class}">{risk_percentage}%</div>
            <div class="progress-track">
                <div class="progress-bar {status_class}" style="width: {risk_percentage}%"></div>
            </div>
            <p style="color: #cbd5e1; font-size: 1.05rem; line-height: 1.6; margin-top: 15px;">
                {status_desc}
            </p>
            <div class="recommendations-box">
                <div class="recommendations-title">
                    <span>📋</span> Panduan Rekomendasi Medis Preventif:
                </div>
                {"".join([f'<div class="recommend-item">{rec}</div>' for rec in recommendations])}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses prediksi: {e}")
