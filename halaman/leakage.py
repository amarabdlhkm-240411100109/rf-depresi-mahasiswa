"""Notebook bagian 8 (uji leakage Suicidal Thoughts) dan 9 (feature importance)."""
import pandas as pd
import streamlit as st

import rf_depresi as rf
import tampilan as tp
from tampilan import angka

tp.judul_halaman("Uji leakage & feature importance", "8–9", "belum ada di Excel")
TANPA_TOOLBAR = {"displayModeBar": False}

# ---------------------------------------------------------------- 8. Uji leakage
st.header("8. Uji leakage: dengan vs tanpa Suicidal Thoughts")
st.markdown(
    "Bagian ini membuktikan dengan data sendiri kenapa Suicidal Thoughts tidak dipakai di model utama. Dua model "
    "dilatih dengan pengaturan yang sama (RF 100 pohon) dan pembagian data yang sama. Satu-satunya perbedaan "
    "adalah ada atau tidaknya Suicidal Thoughts.\n\n"
    "- **Model C:** semua fitur kecuali Suicidal Thoughts (`FITUR_LENGKAP`)\n"
    "- **Model D:** semua fitur + Suicidal Thoughts (`FITUR_LENGKAP_ST`)\n\n"
    "Parmar & Pandya (2026) melakukan uji yang sama dan mendapati ROC-AUC naik dari 0,8701 ke 0,9224 ketika "
    "Suicidal Thoughts dimasukkan. Mereka menganggap kenaikan itu kinerja semu akibat leakage."
)
hasil = {kode: tp.model_terlatih(kode) for kode in "CD"}
cv = {kode: tp.hasil_cv(kode) for kode in "CD"}
tabel_leakage = pd.DataFrame([rf.baris_hasil(rf.NAMA_MODEL[k], cv[k], hasil[k]["uji"]) for k in "CD"]).round(4)
st.dataframe(tabel_leakage, hide_index=True, column_config=tp.KONFIG_ANGKA)

st.markdown("**Efek memasukkan Suicidal Thoughts** (angka = Model D, perubahan = dibanding Model C):")
uji_c, uji_d = hasil["C"]["uji"], hasil["D"]["uji"]
for kolom, (label, kunci) in zip(st.columns(3), [("Akurasi uji", "test_accuracy"), ("F1 uji", "test_f1"),
                                                  ("ROC-AUC uji", "test_roc_auc")]):
    selisih = uji_d[kunci] - uji_c[kunci]
    # st.metric membaca tanda "-" (ASCII) di awal delta untuk menentukan arah panah
    kolom.metric(label, angka(uji_d[kunci], 3), delta=("+" if selisih >= 0 else "") + angka(selisih, 3),
                 help=f"Model C: {angka(uji_c[kunci], 3)}", border=True)

tp.interpretasi(
    "- Menambahkan satu fitur, Suicidal Thoughts, menaikkan ROC-AUC dari 0,864 ke 0,917 dan akurasi dari 0,793 "
    "ke 0,840. Hasil ini hampir sama dengan temuan Parmar & Pandya (2026), yaitu 0,870 → 0,922.\n"
    "- Model D mencapai akurasi sekitar 84%, setara dengan paper-paper yang memakai Suicidal Thoughts. Artinya, "
    "sebagian besar keunggulan paper-paper itu berasal dari fitur yang sebenarnya merupakan gejala depresi.\n"
    "- **Overfitting:** akurasi latih Model C dan D hampir 1,00, tetapi akurasi ujinya jauh lebih rendah "
    "(selisih 0,16–0,21). Ini sejalan dengan Washton dkk. (2026), yang melaporkan akurasi latih > 0,99 dengan "
    "selisih latih–validasi sekitar 0,17."
)
st.markdown("**Kalimat yang bisa dipakai di laporan:**")
st.markdown(
    "> Uji pada data sendiri menunjukkan bahwa memasukkan Suicidal Thoughts menaikkan ROC-AUC dari 0,864 "
    "menjadi 0,917, sejalan dengan Parmar & Pandya (2026). Karena fitur ini adalah gejala depresi (butir 9 "
    "PHQ-9; Kroenke dkk., 2001), kenaikan tersebut termasuk target leakage (Kaufman dkk., 2012), sehingga "
    "model utama tidak memakainya."
)

# ---------------------------------------------------------------- 9. Feature importance
st.header("9. Feature importance: apakah data kita juga mendukung 4 fitur utama?")
st.markdown(
    "Dua cara dipakai, keduanya untuk Model C (semua fitur tanpa Suicidal Thoughts):\n\n"
    "1. **Gini importance (MDI)**: total *Gini Decrease* sebuah fitur di semua node dan semua pohon, lalu "
    "dinormalisasi. Ini konsep yang sama dengan Gini Decrease yang dihitung di Excel untuk memilih split. "
    "Kelemahannya, cara ini cenderung melebih-lebihkan fitur yang punya banyak nilai unik (seperti CGPA dan Age).\n"
    "2. **Permutation importance**: nilai satu fitur di data uji diacak, lalu dilihat seberapa besar akurasinya "
    "turun. Makin besar penurunannya, makin penting fitur itu. Cara ini lebih adil untuk fitur dengan banyak "
    "nilai unik."
)
importance = tp.tabel_importance()
for kolom, nama in zip(st.columns(2, gap="large"), ["Gini importance (MDI)", "Permutation importance"]):
    with kolom:
        st.plotly_chart(tp.grafik_importance(importance, nama, judul=nama), config=TANPA_TOOLBAR)
st.dataframe(importance, hide_index=True, column_config={
    "Gini importance (MDI)": st.column_config.NumberColumn(format="%.4f"),
    "Permutation importance": st.column_config.NumberColumn(format="%.4f"),
})
tp.interpretasi(
    "- **Permutation importance menempatkan tepat 4 fitur utama di peringkat 1–4**: Academic Pressure, "
    "Financial Stress, Age, dan Work/Study Hours. Jadi pemilihan 4 fitur tidak hanya didukung Washton dkk. "
    "(2026) dan Dash dkk. (2026), tetapi juga oleh data kita sendiri.\n"
    "- **CGPA** ada di peringkat 2 menurut MDI, tetapi di peringkat terakhir menurut permutation importance "
    "(nilainya bahkan sedikit negatif). Ini contoh kelemahan MDI: CGPA punya ratusan nilai unik, jadi sering "
    "dipakai untuk split padahal sebenarnya tidak membantu prediksi. Profil rata-rata di bagian 4.4 mendukung "
    "kesimpulan ini, karena rata-rata CGPA hampir sama di kedua kelas."
)

st.subheader("Pembanding: importance Model D (dengan Suicidal Thoughts)")
kiri, kanan = st.columns([2, 3], gap="large", vertical_alignment="center")
with kiri:
    model_d = hasil["D"]
    fitur_d = (pd.Series(model_d["model"].feature_importances_, index=model_d["fitur"])
               .sort_values(ascending=False).rename_axis("Fitur").reset_index(name="Gini importance (MDI) Model D"))
    st.dataframe(fitur_d, hide_index=True, height=tp.tinggi_tabel(len(fitur_d)), column_config={
        "Gini importance (MDI) Model D": st.column_config.NumberColumn(format="%.4f")})
with kanan:
    st.markdown("Suicidal Thoughts langsung menjadi fitur terpenting, sama seperti peringkat di Washton dkk. "
                "(2026).")
