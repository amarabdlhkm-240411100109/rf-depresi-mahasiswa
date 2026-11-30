"""Website Streamlit untuk Tugas 5: Random Forest deteksi depresi mahasiswa.

Setiap halaman di folder halaman/ menyajikan satu bagian notebook Tugas5_RF_Depresi.ipynb.
Kode pipeline-nya ada di rf_depresi.py, komponen tampilan bersama di tampilan.py.

Jalankan dari folder proyek:
    streamlit run app.py
"""
import streamlit as st

import tampilan as tp

st.set_page_config(page_title="RF Depresi Mahasiswa", page_icon="🧠", layout="wide")
tp.pastikan_dataset_ada()

halaman = {
    "": [
        st.Page("halaman/beranda.py", title="Beranda", icon=":material/home:", default=True),
    ],
    "Analisis data": [
        st.Page("halaman/data_awal.py", title="1–2 · Data & cek kualitas", icon=":material/table_view:"),
        st.Page("halaman/preprocessing.py", title="3 · Preprocessing", icon=":material/cleaning_services:"),
        st.Page("halaman/agregasi.py", title="4 · Agregasi", icon=":material/functions:"),
        st.Page("halaman/eda.py", title="5 · EDA", icon=":material/bar_chart:"),
    ],
    "Model Random Forest": [
        st.Page("halaman/modeling.py", title="6 · Modeling", icon=":material/account_tree:"),
        st.Page("halaman/evaluasi.py", title="7 · Evaluasi", icon=":material/fact_check:"),
        st.Page("halaman/leakage.py", title="8–9 · Leakage & fitur", icon=":material/science:"),
    ],
    "Coba model": [
        st.Page("halaman/prediksi.py", title="Prediksi", icon=":material/psychology:"),
    ],
}

navigasi = st.navigation(halaman)
with st.sidebar:
    st.caption("Tugas 5 · Random Forest untuk deteksi depresi mahasiswa. "
               "Dataset: Student Depression Dataset (Kaggle). Hasil model bukan diagnosis.")
navigasi.run()
