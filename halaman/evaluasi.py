"""Notebook bagian 7: evaluasi dan perbandingan (hitungan manual, Model A, Model B)."""
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

import rf_depresi as rf
import tampilan as tp

tp.judul_halaman("Evaluasi dan perbandingan", "7", "sheet 31_Ringkasan")
df_model = tp.data_model()
_, idx_uji = tp.data_split()
y_uji = df_model.loc[idx_uji, rf.TARGET]
hasil = {kode: tp.model_terlatih(kode) for kode in "AB"}
cv = {kode: tp.hasil_cv(kode) for kode in "AB"}

st.markdown("Baris pertama adalah hasil hitungan manual minggu lalu (20 sampel), diambil dari sheet "
            "`31_Ringkasan`. Dua baris lainnya dihitung dari data penuh.")
tabel_hasil = pd.DataFrame([rf.HASIL_MANUAL] + [rf.baris_hasil(rf.NAMA_MODEL[k], cv[k], hasil[k]["uji"])
                                                for k in "AB"]).round(4)
tp.tabel_markdown(tabel_hasil)
st.caption("Tanda –: hitungan manual tidak menghitung akurasi latih dan ROC-AUC.")

st.subheader("Confusion matrix di data uji")
for kolom, (kode, nama) in zip(st.columns(2, gap="large"), [("A", "Model A (3 pohon)"), ("B", "Model B (100 pohon)")]):
    with kolom:
        cm = confusion_matrix(y_uji, hasil[kode]["pred"])
        st.plotly_chart(tp.grafik_confusion(cm, judul=f"Confusion matrix {nama}"),
                        config={"displayModeBar": False})

st.subheader("Classification report di data uji")
for kolom, kode in zip(st.columns(2, gap="large"), "AB"):
    with kolom:
        laporan = classification_report(y_uji, hasil[kode]["pred"], target_names=["Tidak depresi", "Depresi"],
                                        digits=4, output_dict=True)
        laporan = pd.DataFrame(laporan).T
        laporan.loc["accuracy", ["precision", "recall"]] = None  # baris accuracy hanya punya satu angka
        laporan.loc["accuracy", "support"] = len(y_uji)
        st.markdown(f"**Model {kode}**")
        tp.tabel_markdown(laporan.rename_axis("Kelas").reset_index(), desimal={"support": 0})

tp.interpretasi(
    "- **Manual vs kode.** Hitungan manual mendapat akurasi 0,75. Model A dengan setting yang sama di data penuh "
    "mendapat 0,747 (CV) dan 0,762 (uji), sangat dekat. Bedanya, hasil manual sangat tidak stabil (standar "
    "deviasi CV 0,20, karena tiap fold hanya berisi 4 data), sedangkan di data penuh standar deviasinya hanya "
    "0,008.\n"
    "- **Recall depresi tinggi.** Model A berhasil menemukan 86% mahasiswa yang benar-benar depresi (recall "
    "0,860). Untuk skrining, recall tinggi itu penting: lebih baik salah menandai mahasiswa yang sehat daripada "
    "melewatkan mahasiswa yang depresi.\n"
    "- **Kelemahan.** Kelas tidak depresi lebih sulit dikenali (recall 0,67 di Model B), artinya cukup banyak "
    "mahasiswa sehat yang diprediksi depresi.\n"
    "- **Pembanding paper.** Akurasi ini lebih rendah dari paper dengan dataset yang sama (sekitar 84%), karena "
    "paper-paper itu (misalnya Dash dkk., 2026; Utami & Kurniawan, 2026) memakai semua fitur, termasuk "
    "Suicidal Thoughts. Bagian 8 menunjukkan bahwa dengan fitur yang sama, model kita juga mencapai sekitar 84%."
)
