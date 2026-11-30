"""Notebook bagian 4: agregasi (persentase depresi per kelompok, pivot, profil rata-rata)."""
import streamlit as st

import rf_depresi as rf
import tampilan as tp

tp.judul_halaman("Agregasi", "4", "belum ada di Excel")
agg = tp.tabel_agregasi()
df_model = tp.data_model()

st.markdown(
    "Agregasi berarti meringkas data per kelompok dengan `groupby`. Karena `Depression` bernilai 0/1, "
    "**rata-ratanya sama dengan persentase mahasiswa yang depresi** di kelompok itu. Untuk Age dan "
    "Work/Study Hours, nilainya dikelompokkan dulu (*binning*) supaya tabelnya ringkas."
)

# ---------------------------------------------------------------- 4.1
st.header("4.1 Persentase depresi per fitur utama")
for baris in (["Academic Pressure", "Financial Stress"], ["Kelompok Umur", "Kelompok Jam Belajar"]):
    for kolom, nama in zip(st.columns(2, gap="large"), baris):
        with kolom:
            st.markdown(f"**{nama}**")
            tp.tabel_depresi(agg[nama], nama)
tp.interpretasi(
    "- **Academic Pressure:** makin tinggi tekanan akademik, makin tinggi persentase depresi. Angkanya naik "
    "terus dari 19,4% (level 1) ke 86,1% (level 5), pola paling tajam di antara 4 fitur.\n"
    "- **Financial Stress:** polanya sama, dari 31,8% (level 1) ke 81,2% (level 5).\n"
    "- **Umur:** arahnya terbalik, mahasiswa yang lebih muda lebih banyak yang depresi: 71,3% di umur 18–21, "
    "turun ke 41,0% di umur 30–34. Kelompok 35+ hanya 47 orang, jadi angkanya (25,5%) kurang bisa diandalkan.\n"
    "- **Jam belajar/kerja:** makin lama, makin tinggi, dari 41,6% (0–3 jam) sampai 69,0% (10–12 jam).\n\n"
    "Keempat fitur utama menunjukkan pola yang jelas dan konsisten, jadi masuk akal dipakai untuk memprediksi "
    "depresi."
)

# ---------------------------------------------------------------- 4.2
st.header("4.2 Persentase depresi per fitur lain")
fitur_lain = ["Gender", "Sleep Duration", "Dietary Habits", "Family History", "Suicidal Thoughts"]
for awal in range(0, len(fitur_lain), 2):
    for kolom, nama in zip(st.columns(2, gap="large"), fitur_lain[awal:awal + 2]):
        with kolom:
            st.markdown(f"**{nama}**")
            tp.tabel_depresi(agg[nama], nama)
tp.interpretasi(
    "- **Gender:** hampir sama (58,4% perempuan vs 58,6% laki-laki), jadi Gender hampir tidak membedakan.\n"
    "- **Sleep Duration dan Dietary Habits:** ada polanya, tetapi lebih lemah. Tidur kurang dari 5 jam 64,5% "
    "vs lebih dari 8 jam 50,9%; pola makan tidak sehat 70,7% vs sehat 45,3%.\n"
    "- **Family History:** selisihnya kecil (61,2% vs 56,0%).\n"
    "- **Suicidal Thoughts:** selisihnya paling besar, 79,1% vs 23,2%. Ini sesuai dengan alasan fitur ini "
    "tidak dipakai: hubungannya terlalu dekat dengan label, karena pikiran bunuh diri adalah bagian dari "
    "gejala depresi itu sendiri."
)

# ---------------------------------------------------------------- 4.3
st.header("4.3 Pivot: Academic Pressure × Financial Stress")
st.markdown("Tabel dua arah ini memperlihatkan persentase depresi ketika dua tekanan terjadi bersamaan. "
            "Baris = Academic Pressure, kolom = Financial Stress, isi = % depresi.")
pivot = rf.pivot_tekanan(tp.data_agregasi())
pivot.index = [f"Academic Pressure {i:.0f}" for i in pivot.index]
pivot.columns = [f"Financial Stress {c:.0f}" for c in pivot.columns]
st.dataframe(pivot, column_config={k: st.column_config.NumberColumn(k, format="%.1f%%") for k in pivot.columns})
st.caption("Versi heatmap tabel ini ada di halaman 5 · EDA.")

# ---------------------------------------------------------------- 4.4
st.header("4.4 Profil rata-rata: mahasiswa depresi vs tidak depresi")
_, fitur_lengkap_st = rf.kelompok_fitur(df_model)
st.dataframe(rf.profil_kelas(df_model, fitur_lengkap_st), height=tp.tinggi_tabel(len(fitur_lengkap_st)),
             column_config={
    k: st.column_config.NumberColumn(k, format="%.2f")
    for k in ["Rata-rata tidak depresi (0)", "Rata-rata depresi (1)", "Selisih"]
})
st.caption("Kolom hasil encoding (Gender, Sleep Duration, Dietary Habits, Family History, Suicidal Thoughts) "
           "dirata-rata dalam bentuk angka, lihat tabel encoding di halaman 3.")
tp.interpretasi(
    "- **Pivot:** dua tekanan itu saling memperkuat. Di antara mahasiswa dengan Academic Pressure 1 dan "
    "Financial Stress 1, hanya 7,2% yang depresi. Kalau keduanya bernilai 5, angkanya mencapai 95,4%.\n"
    "- **Profil rata-rata:** mahasiswa yang depresi rata-rata punya Academic Pressure lebih tinggi (3,69 vs "
    "2,36), Financial Stress lebih tinggi (3,58 vs 2,52), jam belajar lebih lama (7,81 vs 6,24 jam), dan umur "
    "lebih muda (24,9 vs 27,1 tahun). CGPA hampir sama (7,69 vs 7,62), jadi IPK hampir tidak membedakan."
)
