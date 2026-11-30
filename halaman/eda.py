"""Notebook bagian 5: Exploratory Data Analysis (EDA)."""
import streamlit as st

import rf_depresi as rf
import tampilan as tp

tp.judul_halaman("Exploratory Data Analysis (EDA)", "5", "belum ada di Excel")
df_clean, _, _ = tp.data_bersih()
agg = tp.tabel_agregasi()
w = tp.warna()
rata_rata = df_clean[rf.TARGET].mean() * 100
TANPA_TOOLBAR = {"displayModeBar": False}

st.markdown("Agregasi menghasilkan angka, sedangkan EDA menampilkan pola yang sama dalam bentuk grafik supaya "
            "lebih mudah dibaca. Arahkan kursor ke grafik untuk melihat angka persisnya.")

# ---------------------------------------------------------------- 5.1
st.header("5.1 Distribusi label")
st.plotly_chart(tp.grafik_distribusi_label(df_clean), config=TANPA_TOOLBAR)
st.caption(f"Data bersih: {tp.angka(len(df_clean))} mahasiswa.")

# ---------------------------------------------------------------- 5.2
st.header("5.2 Persentase depresi per level fitur utama")
for baris in (["Academic Pressure", "Financial Stress"], ["Kelompok Umur", "Kelompok Jam Belajar"]):
    for kolom, nama in zip(st.columns(2, gap="large"), baris):
        with kolom:
            st.plotly_chart(tp.grafik_persen_depresi(agg[nama], nama, rata_rata, judul=f"% depresi per {nama}"),
                            config=TANPA_TOOLBAR)
tp.interpretasi(
    "Grafik ini adalah versi visual tabel agregasi 4.1. Garis titik-titik adalah rata-rata keseluruhan "
    f"({tp.persen(rata_rata)}), jadi batang di atas garis berarti kelompok itu lebih berisiko dari rata-rata. "
    "Academic Pressure ≥ 3, Financial Stress ≥ 3, umur 18–29 tahun, dan jam belajar ≥ 7 jam berada di atas "
    "rata-rata."
)

# ---------------------------------------------------------------- 5.3
st.header("5.3 Sebaran fitur utama per kelas")
kiri, kanan = st.columns(2, gap="large")
with kiri:
    st.plotly_chart(tp.grafik_sebaran(df_clean, "Academic Pressure", judul="Academic Pressure"),
                    config=TANPA_TOOLBAR)
    st.plotly_chart(tp.grafik_histogram(df_clean, "Age", lebar_bin=2, judul="Age (lebar bin 2 tahun)"),
                    config=TANPA_TOOLBAR)
with kanan:
    st.plotly_chart(tp.grafik_sebaran(df_clean, "Financial Stress", judul="Financial Stress"),
                    config=TANPA_TOOLBAR)
    st.plotly_chart(tp.grafik_sebaran(df_clean, "Work/Study Hours", judul="Work/Study Hours"),
                    config=TANPA_TOOLBAR)
st.caption("Biru = tidak depresi (0), oranye = depresi (1).")

# ---------------------------------------------------------------- 5.4
st.header("5.4 Boxplot umur per kelas (cek outlier)")
kiri, kanan = st.columns([3, 2], gap="large", vertical_alignment="center")
with kiri:
    st.plotly_chart(tp.grafik_boxplot(df_clean, "Age", judul="Umur per kelas"), config=TANPA_TOOLBAR)
with kanan:
    median = df_clean.groupby(rf.TARGET)["Age"].median()
    tp.interpretasi(
        f"Median umur mahasiswa yang depresi ({median[1]:.0f} tahun) lebih rendah dari yang tidak depresi "
        f"({median[0]:.0f} tahun). Titik-titik di bagian atas adalah outlier umur yang tetap dipertahankan "
        "(alasannya di tabel preprocessing, no. 7)."
    )

# ---------------------------------------------------------------- 5.5
st.header("5.5 Heatmap Academic Pressure × Financial Stress")
kiri, kanan = st.columns([3, 2], gap="large", vertical_alignment="center")
with kiri:
    pivot = rf.pivot_tekanan(tp.data_agregasi())
    st.plotly_chart(tp.grafik_heatmap(pivot, w["skala_oranye"], 0, 100, "%{z:.0f}", "Financial Stress",
                                      "Academic Pressure", "%{z:.1f}% depresi", judul_warna="% depresi",
                                      judul="% depresi: Academic Pressure × Financial Stress", tinggi=420),
                    config=TANPA_TOOLBAR)
with kanan:
    tp.interpretasi(
        "Persentase depresi makin tinggi ke arah kanan bawah (warnanya makin kuat). Pola ini menjelaskan kenapa "
        "Random Forest memakai kombinasi kedua fitur tersebut: pohon di bagian 6.3 memakai Academic Pressure di "
        "node akar, lalu Financial Stress di cabang berikutnya."
    )

# ---------------------------------------------------------------- 5.6
st.header("5.6 Korelasi antarfitur")
st.markdown("Korelasi Pearson antara semua fitur (setelah encoding) dan label. Nilai mendekati +1 atau −1 "
            "berarti hubungannya kuat, sedangkan nilai mendekati 0 berarti lemah.")
korelasi = tp.korelasi()
kiri, kanan = st.columns([3, 1], gap="large")
with kiri:
    st.plotly_chart(tp.grafik_heatmap(korelasi, w["skala_divergen"], -1, 1, "%{z:.2f}", "", "",
                                      "korelasi %{z:.3f}", judul_warna="korelasi",
                                      judul="Korelasi antarfitur dan label", tinggi=620),
                    config=TANPA_TOOLBAR)
with kanan:
    st.markdown("**Korelasi dengan Depression**")
    dengan_label = (korelasi[rf.TARGET].drop(rf.TARGET).sort_values(ascending=False)
                    .rename_axis("Fitur").reset_index(name="Korelasi"))
    st.dataframe(dengan_label, hide_index=True, height=tp.tinggi_tabel(len(dengan_label)), column_config={
        "Korelasi": st.column_config.NumberColumn(format="%.3f")})
tp.interpretasi(
    "- Urutan korelasi dengan label: Suicidal Thoughts (0,55), Academic Pressure (0,48), Financial Stress "
    "(0,36), lalu Age (−0,23) dan Work/Study Hours (0,21). Tanda negatif pada Age berarti makin tua, makin "
    "kecil kemungkinan depresi. Urutan ini sama dengan Washton dkk. (2026): Suicidal Thoughts > Academic "
    "Pressure > Financial Stress > Age > Work/Study Hours.\n"
    "- Korelasi antarfitur paling tinggi hanya 0,26 (Academic Pressure dengan Suicidal Thoughts), jadi tidak "
    "ada dua fitur yang isinya dobel (tidak ada multikolinearitas).\n"
    "- Korelasi Pearson hanya mengukur hubungan garis lurus. Pengaruh fitur yang lebih lengkap dilihat lewat "
    "feature importance di bagian 9."
)
