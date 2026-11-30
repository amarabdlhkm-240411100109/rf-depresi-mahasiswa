"""Notebook bagian 6: pembagian data, Model A, contoh pohon, voting, dan Model B."""
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score

import rf_depresi as rf
import tampilan as tp
from tampilan import angka, persen

tp.judul_halaman("Modeling Random Forest", "6",
                 "kolom Pembagian Data, sheet 2_Cross-Validation, 5_Parameter, P1–P3, dan Voting")
df_model = tp.data_model()
idx_latih, idx_uji = tp.data_split()
y = df_model[rf.TARGET]


def tabel_cv(cv):
    """Tabel per fold + baris rata-rata dan standar deviasi."""
    st.dataframe(cv, hide_index=True, column_config=tp.KONFIG_ANGKA)
    ringkas = cv.drop(columns="Fold").agg(["mean", "std"]).rename(index={"mean": "Rata-rata", "std": "Std"})
    st.dataframe(ringkas, column_config=tp.KONFIG_ANGKA)


# ---------------------------------------------------------------- 6.1
st.header("6.1 Pembagian data 80:20")
st.markdown("`stratify=y` menjaga proporsi depresi/tidak depresi tetap sama di data latih dan data uji, sama "
            "seperti di Excel (8 depresi dan 8 tidak di data latih). Pembagian dilakukan **sekali**, dan "
            "indeksnya dipakai ulang oleh semua model supaya perbandingannya adil.")
tp.baris_metrik([
    ("Data latih", f"{angka(len(idx_latih))} baris", None),
    ("% depresi di data latih", persen(y.loc[idx_latih].mean() * 100, 2), None),
    ("Data uji", f"{angka(len(idx_uji))} baris", None),
    ("% depresi di data uji", persen(y.loc[idx_uji].mean() * 100, 2), None),
])

# ---------------------------------------------------------------- 6.2
st.header("6.2 Model A: setting sama dengan hitungan manual")
st.markdown("""
| Aturan di sheet `5_Parameter` | Parameter scikit-learn |
|---|---|
| 3 pohon (P1, P2, P3) | `n_estimators=3` |
| 2 dari 4 fitur dipilih acak di setiap node | `max_features=2` |
| Gini untuk memilih split | `criterion="gini"` |
| Berhenti di kedalaman 3 | `max_depth=3` |
| Bootstrap: ambil n data dengan pengembalian | `bootstrap=True` |
| Angka acak disimpan sebagai angka tetap | `random_state=42` |
| Threshold = (Xi + Xi+1) / 2 | Sama, scikit-learn juga memakai titik tengah dua nilai berurutan |
| Pilih split dengan Gini Decrease terbesar | Sama |
""")
st.markdown("**Cross validation.** Di Excel dipakai 4-fold karena data latihnya hanya 16 baris. Dengan data penuh "
            "dipakai **stratified 5-fold**, mengikuti Dash dkk. (2026) yang memakai dataset yang sama. Cross "
            "validation hanya dilakukan di data latih; data uji baru dipakai di akhir, sama seperti di Excel.")
tabel_cv(tp.hasil_cv("A"))

hasil_a = tp.model_terlatih("A")
model_a = hasil_a["model"]
st.markdown("**Hasil di data uji Model A** (dilatih ulang dengan seluruh data latih):")
tp.metrik_uji(hasil_a["uji"])

# ---------------------------------------------------------------- 6.3
st.header("6.3 Melihat pohon Model A")
st.markdown("Padanan sheet `7_F1_P1` dan seterusnya. Setiap node berisi aturan split (fitur ≤ threshold), nilai "
            "Gini, jumlah data (`sampel`), proporsi depresi, dan kelas mayoritas. Panah kiri berarti aturannya "
            "benar (**ya**, ≤ threshold), panah kanan berarti salah (**tidak**). Karena bootstrap, `sampel` di "
            "node akar lebih kecil dari jumlah data latih, sebab data yang terambil lebih dari sekali hanya "
            "dihitung sekali.")
for tab, pohon in zip(st.tabs(["Pohon 1", "Pohon 2", "Pohon 3"]), model_a.estimators_):
    with tab:
        st.graphviz_chart(tp.pohon_ke_dot(pohon, rf.FITUR_UTAMA), width="stretch")
st.caption("Warna node mengikuti kelas mayoritas (biru = tidak depresi, oranye = depresi); makin pekat, "
           "makin murni nodenya.")

# ---------------------------------------------------------------- 6.4
st.header("6.4 Voting")
st.markdown("Di Excel, prediksi akhir adalah kelas yang dipilih minimal 2 dari 3 pohon (*hard voting*, cara asli "
            "Breiman, 2001). scikit-learn sedikit berbeda: probabilitas dari semua pohon dirata-rata, lalu "
            "dipilih kelas dengan probabilitas tertinggi (*soft voting*). Di sini keduanya dihitung dan "
            "dibandingkan.")
X_uji = df_model.loc[idx_uji, rf.FITUR_UTAMA]
y_uji = y.loc[idx_uji]
pred_per_pohon, pred_hard = rf.voting_pohon(model_a, X_uji)
pred_a = hasil_a["pred"]

contoh = pd.DataFrame(pred_per_pohon.T[:8], columns=["Pohon 1", "Pohon 2", "Pohon 3"])
contoh["Hard voting (min. 2 dari 3)"] = pred_hard[:8]
contoh["scikit-learn (soft voting)"] = pred_a[:8]
contoh["Label asli"] = y_uji.values[:8]
kiri, kanan = st.columns([3, 2], gap="large")
with kiri:
    st.dataframe(contoh, hide_index=True)
    st.caption("8 baris pertama data uji. 1 = depresi, 0 = tidak depresi.")
with kanan:
    tp.baris_metrik([("Hard = soft voting", persen((pred_hard == pred_a).mean() * 100, 2), "Persentase data uji yang prediksinya sama.")])
    tp.baris_metrik([
        ("Akurasi hard voting", angka(accuracy_score(y_uji, pred_hard), 4), None),
        ("Akurasi soft voting", angka(accuracy_score(y_uji, pred_a), 4), None),
    ])
tp.interpretasi(
    "Prediksi akhir kedua cara sama pada 99,21% data uji. Perbedaan hanya muncul ketika pohon-pohonnya tidak "
    "sepakat dan tingkat keyakinan tiap pohon berbeda. Akurasinya hampir identik (0,7608 vs 0,7619), jadi "
    "memakai Random Forest dari scikit-learn tidak mengubah kesimpulan dari aturan voting manual."
)

# ---------------------------------------------------------------- 6.5
st.header("6.5 Model B: Random Forest 100 pohon")
st.markdown("Model A sengaja dibuat kecil supaya bisa dibandingkan dengan hitungan manual. Untuk data sebesar ini "
            "dipakai pengaturan yang lebih umum: 100 pohon (nilai bawaan scikit-learn) dan pohon dibiarkan tumbuh "
            "tanpa batas kedalaman. Probst dkk. (2019) menjelaskan bahwa menambah jumlah pohon membuat hasil "
            "Random Forest lebih stabil. `max_features=2` tetap sama dengan aturan manual (dan sama dengan "
            "bawaan scikit-learn, √4 = 2).\n\n"
            "Yang perlu diperhatikan di sini adalah **overfitting**: Washton dkk. (2026) menemukan RF di dataset "
            "ini mencapai akurasi latih > 0,99 tetapi jauh lebih rendah di data validasi. Karena itu akurasi latih "
            "dan akurasi uji ditampilkan berdampingan.")
tabel_cv(tp.hasil_cv("B"))
st.markdown("**Hasil di data uji Model B:**")
tp.metrik_uji(tp.model_terlatih("B")["uji"])
tp.interpretasi(
    "Akurasi latih Model B 0,830, sedangkan akurasi ujinya 0,756. Selisih 0,07 ini tanda overfitting ringan: "
    "pohon tanpa batas kedalaman mulai menghafal kombinasi nilai di data latih. Model A, yang dibatasi "
    "kedalaman 3, tidak overfitting (latih 0,749, uji 0,762) dan justru sedikit lebih baik di data uji. Dengan "
    "hanya 4 fitur yang nilainya bulat, informasi yang tersedia terbatas, sehingga pohon yang lebih dalam tidak "
    "menambah kemampuan dan malah menghafal noise."
)
