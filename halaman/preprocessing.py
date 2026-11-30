"""Notebook bagian 3: cleaning, encoding, dan pemilihan fitur."""
import pandas as pd
import streamlit as st

import rf_depresi as rf
import tampilan as tp
from tampilan import angka, persen

tp.judul_halaman("Preprocessing", "3", "sheet 1_Dataset_20Sample (pilih fitur)")
_, df = tp.data_mentah()
df_clean, tabel_log, d4 = tp.data_bersih()
df_model = tp.data_model()

# ---------------------------------------------------------------- 3.1 Cleaning
st.header("3.1 Cleaning")
st.markdown("Keputusan berikut diambil dari tabel temuan di halaman sebelumnya. Jumlah baris dicatat di setiap "
            "langkah supaya terlihat berapa data yang dibuang.")
st.markdown("""
| No | Masalah | Tindakan | Alasan |
|---|---|---|---|
| 1 | Financial Stress kosong (3 baris) | Baris dibuang | Hanya 0,01% data. Li dkk. (2026) yang memakai dataset yang sama juga tersisa 27.898 baris setelah data kosong dibuang |
| 2 | Profession bukan Student (31 baris) | Baris dibuang | Objek penelitian ini mahasiswa |
| 3 | Academic Pressure, Study Satisfaction, atau CGPA bernilai 0 | Baris dibuang | Di luar skala yang valid (skala 1–5, IPK harus > 0) |
| 4 | Sleep Duration atau Dietary Habits = "Others" | Baris dibuang | Artinya tidak jelas dan jumlahnya sangat sedikit |
| 5 | Kolom id, Profession, Work Pressure, Job Satisfaction | Kolom dibuang | id bukan karakteristik mahasiswa; tiga kolom lain isinya (hampir) seragam setelah langkah 2 |
| 6 | City (52 kategori, ada nama orang dan angka) dan Degree (28 kategori) | Kolom dibuang | City banyak salah input; keduanya punya terlalu banyak kategori dan tidak termasuk 7 prediktor teratas di Washton dkk. (2026) |
| 7 | Age di atas batas IQR (12 baris) | **Dipertahankan** | Umur 35–59 tahun masih mungkin untuk mahasiswa (misalnya S2/S3). Random Forest membagi data memakai threshold, jadi nilai ekstrem tidak banyak berpengaruh |
""")

st.subheader("Log cleaning")
total_buang = len(df) - len(df_clean)
kiri, kanan = st.columns([3, 2], gap="large")
with kiri:
    st.dataframe(tabel_log, hide_index=True)
with kanan:
    tp.baris_metrik([
        ("Total baris dibuang", angka(total_buang), None),
        ("Dari data asli", persen(total_buang / len(df) * 100, 2), None),
    ])
    st.markdown(f"Data bersih: **{angka(df_clean.shape[0])} baris × {df_clean.shape[1]} kolom**.")

st.subheader("Cek kolom yang hampir seragam")
st.markdown("Sebelum kolom dibuang, cek dulu apakah Profession, Work Pressure, dan Job Satisfaction memang "
            "seragam setelah baris non-mahasiswa dibuang:")
for kolom, nama in zip(st.columns(3), ["Profession", "Work Pressure", "Job Satisfaction"]):
    with kolom:
        isi = d4[nama].value_counts().rename_axis(nama).reset_index(name="jumlah")
        st.dataframe(isi, hide_index=True)
js_bukan_nol = int((d4["Job Satisfaction"] != 0).sum())
st.markdown(f"Profession dan Work Pressure hanya berisi satu nilai. Job Satisfaction hampir seragam: hanya "
            f"{js_bukan_nol} dari {angka(len(d4))} baris yang bukan 0. Ketiganya tidak bisa membedakan mahasiswa "
            f"yang depresi dan yang tidak. Kolom yang dibuang: "
            + ", ".join(f"`{k}`" for k in rf.KOLOM_DIBUANG) + ".")
st.dataframe(df_clean.head(100), height=280)
st.caption("100 baris pertama data bersih (`df_clean`).")

# ---------------------------------------------------------------- 3.2 Encoding
st.header("3.2 Encoding: mengubah teks menjadi angka")
st.markdown(
    "- Kolom dua pilihan (Gender, Suicidal Thoughts, Family History) diubah menjadi 0/1.\n"
    "- Sleep Duration dan Dietary Habits punya urutan, jadi diberi angka berurutan (*ordinal encoding*).\n"
    "- Tidak ada normalisasi, sama seperti di Excel. Random Forest hanya membandingkan nilai fitur dengan "
    "threshold, jadi skala fitur tidak berpengaruh."
)
peta = pd.DataFrame([(kolom, asli, kode) for kolom, isi in rf.ENCODING.items() for asli, kode in isi.items()],
                    columns=["Kolom", "Nilai asli", "Angka"])
kiri, kanan = st.columns([2, 3], gap="large")
with kiri:
    st.dataframe(peta, hide_index=True, height=490)
with kanan:
    st.markdown("`df_clean` (masih berupa teks) dipakai untuk agregasi dan EDA supaya tabel dan grafiknya mudah "
                "dibaca. `df_model` (sudah berupa angka) dipakai untuk model.")
    st.dataframe(df_model.head(100), height=300)
    ada_kosong = bool(df_model.isna().sum().sum())
    st.markdown(f"Ada nilai kosong setelah encoding? **{'Ya' if ada_kosong else 'Tidak'}**")

# ---------------------------------------------------------------- 3.3 Pemilihan fitur
st.header("3.3 Pemilihan fitur")
fitur_lengkap, fitur_lengkap_st = rf.kelompok_fitur(df_model)
st.markdown(
    "| Kelompok | Isi | Dipakai untuk |\n|---|---|---|\n"
    f"| `FITUR_UTAMA` ({len(rf.FITUR_UTAMA)} fitur) | {', '.join(rf.FITUR_UTAMA)} | "
    "Model utama, sama dengan hitungan manual |\n"
    f"| `FITUR_LENGKAP` ({len(fitur_lengkap)} fitur) | Semua fitur kecuali Suicidal Thoughts: "
    f"{', '.join(fitur_lengkap)} | Pembanding, dan cek feature importance dari data sendiri |\n"
    f"| `FITUR_LENGKAP_ST` ({len(fitur_lengkap_st)} fitur) | `FITUR_LENGKAP` + Suicidal Thoughts | "
    "Uji leakage (bagian 8) |"
)
st.markdown(
    "**Dasar 4 fitur utama:** keempatnya adalah peringkat 2–5 feature importance di Washton dkk. (2026), "
    "setelah Suicidal Thoughts, dan juga 4 fitur teratas SHAP di Dash dkk. (2026). Kedua paper memakai "
    "dataset yang sama.\n\n"
    "**Kenapa Suicidal Thoughts tidak dipakai di model utama:** pikiran bunuh diri adalah salah satu gejala "
    "depresi (butir ke-9 PHQ-9; Kroenke dkk., 2001). Memakainya untuk memprediksi depresi termasuk *target "
    "leakage* (Kaufman dkk., 2012). Buktinya diuji di bagian 8."
)
