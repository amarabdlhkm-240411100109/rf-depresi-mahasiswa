"""Beranda: ringkasan proyek, peta isi website, dan ringkasan temuan (notebook bagian 11)."""
import streamlit as st

import rf_depresi as rf
import tampilan as tp
from tampilan import angka, persen

df_raw, _ = tp.data_mentah()
df_model = tp.data_model()
uji_a = tp.model_terlatih("A")["uji"]

st.title("Deteksi depresi mahasiswa dengan Random Forest")
st.markdown(
    "Website ini menyajikan notebook **Tugas5_RF_Depresi.ipynb** dalam bentuk interaktif. Semua tabel, "
    "grafik, dan model dihitung ulang langsung dari dataset dengan kode dan `random_state` yang sama "
    "dengan notebook, jadi angkanya sama persis."
)

tp.baris_metrik([
    ("Mahasiswa (data bersih)", angka(len(df_model)),
     f"Setelah cleaning, dari {angka(len(df_raw))} baris data asli."),
    ("Mahasiswa depresi", persen(df_model[rf.TARGET].mean() * 100), "Proporsi label Depression = 1 di data bersih."),
    ("Akurasi uji Model A", angka(uji_a["test_accuracy"], 3), "Model yang dipakai di halaman Prediksi."),
    ("Recall depresi Model A", angka(uji_a["test_recall"], 3),
     "Dari semua mahasiswa yang benar-benar depresi di data uji, persentase yang berhasil ditemukan model."),
])

kiri, kanan = st.columns([3, 2], gap="large")
with kiri:
    st.subheader("Tentang proyek")
    st.markdown(
        "- **Dataset:** Student Depression Dataset (Kaggle), 27.901 baris × 18 kolom.\n"
        "- **Metode:** Random Forest, yaitu *ensemble learning* dari banyak pohon keputusan: setiap pohon "
        "dilatih dengan sampel bootstrap, memilih fitur secara acak di setiap node, lalu hasilnya di-*voting*.\n"
        "- **Fitur utama:** Age, Academic Pressure, Financial Stress, Work/Study Hours.\n"
        "- **Model untuk prediksi:** Model A (3 pohon, kedalaman 3), setting yang sama dengan hitungan manual "
        "di Excel. Dipilih karena rata-rata F1 cross validation-nya lebih tinggi daripada Model B "
        "(0,796 vs 0,783)."
    )
with kanan:
    with st.container(border=True):
        st.markdown("**Coba modelnya**")
        st.caption("Masukkan umur, tekanan akademik, tekanan keuangan, dan jam belajar. "
                   "Lihat bagaimana ketiga pohon memberi suara.")
        st.page_link("halaman/prediksi.py", label="Buka halaman Prediksi", icon=":material/arrow_forward:")

st.subheader("Isi website")
st.caption("Setiap halaman mengikuti satu bagian notebook. Padanan sheet Excel hitungan manual ditulis di bawahnya.")
PETA = [
    ("halaman/data_awal.py", "1–2 · Data & cek kualitas",
     "Load data, nilai kosong, duplikat, distribusi label, tabel temuan.", "0_DataAsli, 4_Cek_Data"),
    ("halaman/preprocessing.py", "3 · Preprocessing",
     "Cleaning, encoding, dan pemilihan fitur.", "1_Dataset_20Sample (pilih fitur)"),
    ("halaman/agregasi.py", "4 · Agregasi",
     "Persentase depresi per kelompok, pivot, profil rata-rata.", "belum ada"),
    ("halaman/eda.py", "5 · EDA",
     "Distribusi, sebaran per kelas, heatmap, korelasi.", "belum ada"),
    ("halaman/modeling.py", "6 · Modeling",
     "Pembagian data, cross validation, pohon, voting, Model B.",
     "2_Cross-Validation, 5_Parameter, P1–P3, Voting"),
    ("halaman/evaluasi.py", "7 · Evaluasi",
     "Perbandingan hitungan manual dan kode, confusion matrix.", "31_Ringkasan"),
    ("halaman/leakage.py", "8–9 · Leakage & fitur",
     "Uji Suicidal Thoughts dan feature importance.", "belum ada"),
    ("halaman/prediksi.py", "Prediksi",
     "Coba Model A dengan data sendiri.", "Voting (per pohon)"),
]
for awal in range(0, len(PETA), 4):
    for kolom, (path, judul, isi, excel) in zip(st.columns(4), PETA[awal:awal + 4]):
        with kolom.container(border=True):
            st.page_link(path, label=f"**{judul}**")
            st.caption(f"{isi}  \nExcel: {excel}")

st.subheader("Ringkasan temuan")
st.markdown(
    "1. **Data.** Dari 27.901 baris, 78 baris (0,28%) dibuang karena kosong, bukan mahasiswa, bernilai di "
    "luar skala, atau berkategori \"Others\". Tersisa 27.823 baris dengan 11 fitur dan 1 label.\n"
    "2. **Agregasi dan EDA.** Keempat fitur utama punya pola yang jelas. Persentase depresi naik seiring "
    "Academic Pressure (19% → 86%), Financial Stress (32% → 81%), dan jam belajar (42% → 69%), serta turun "
    "seiring umur (71% di umur 18–21 → 41% di umur 30–34).\n"
    "3. **Model A (setting sama dengan hitungan manual).** Di data penuh, akurasi CV-nya 0,747 dan akurasi "
    "ujinya 0,762, sangat dekat dengan hitungan manual (0,75), tetapi jauh lebih stabil.\n"
    "4. **Model B (100 pohon).** Tidak lebih baik (akurasi uji 0,756) dan mulai overfitting (akurasi latih "
    "0,830). Dengan 4 fitur, membatasi kedalaman pohon justru membantu. Karena F1 CV Model A lebih tinggi, "
    "Model A dipilih untuk UI.\n"
    "5. **Uji leakage.** Suicidal Thoughts menaikkan ROC-AUC dari 0,864 ke 0,917, sejalan dengan Parmar & "
    "Pandya (2026). Inilah alasan berbasis data untuk tidak memakainya.\n"
    "6. **Feature importance.** Permutation importance di data sendiri menempatkan 4 fitur utama di "
    "peringkat 1–4.\n"
    "7. **Langkah berikutnya.** Tuning hyperparameter, misalnya `max_depth` dan `n_estimators` dengan "
    "GridSearchCV seperti Utami & Kurniawan (2026)."
)

st.subheader("Keterbatasan")
st.markdown(
    "- Washton dkk. (2026) menyebut dataset ini **sintetis**: label depresinya dibuat secara algoritmik dari "
    "kombinasi fitur, bukan dari diagnosis klinis. Hasil model menggambarkan pola di dataset, belum tentu "
    "kondisi mahasiswa sebenarnya.\n"
    "- Semua data berasal dari jawaban responden (*self-report*).\n"
    "- Model memakai pengaturan bawaan dan belum dituning."
)
st.info(tp.TEKS_DISCLAIMER, icon=":material/info:")

with st.expander("Referensi"):
    st.markdown(
        "- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. doi:10.1023/A:1010933404324\n"
        "- Dash, S. K., Pradhan, D. K., Ahmed, M. A., & Mohammed, Q. (2026). Actionable and Trustworthy AI for "
        "Student Depression Prediction Using Multi-Level Explainability. *IJACSA*, 17(10), 526–535.\n"
        "- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, "
        "detection, and avoidance. *ACM TKDD*, 6(4), 15. doi:10.1145/2382577.2382579\n"
        "- Kroenke, K., Spitzer, R. L., & Williams, J. B. (2001). The PHQ-9: validity of a brief depression "
        "severity measure. *J Gen Intern Med*, 16(9), 606–613.\n"
        "- Li dkk. (2026). Explaining factors influencing students' depression with a deep learning approach. "
        "*Frontiers in Psychology*, 16, 1684274. doi:10.3389/fpsyg.2025.1684274\n"
        "- Parmar, M., & Pandya, S. D. (2026). Early Depression Risk Screening using Leakage-Aware Ensemble "
        "Learning with Probability Calibration. *IRJMT*, 8(5), 230–244. doi:10.54392/irjmt26513\n"
        "- Probst, P., Wright, M. N., & Boulesteix, A.-L. (2019). Hyperparameters and tuning strategies for "
        "random forest. *WIREs Data Mining and Knowledge Discovery*, 9(3), e1301. doi:10.1002/widm.1301\n"
        "- Utami & Kurniawan (2026). Optimasi Hyperparameter Random Forest untuk Klasifikasi Depresi "
        "Mahasiswa. *BITS*, 7(4), 2370–2382. doi:10.47065/bits.v7i4.9366\n"
        "- Washton, J., Owens, T., Sierra, A., & Toma, M. (2026). Identifying predictors of student "
        "depression through validated machine learning pipelines. *Frontiers in Medicine*, 13. "
        "doi:10.3389/fmed.2026.1864665"
    )
