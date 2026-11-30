"""Pipeline Random Forest untuk deteksi depresi mahasiswa.

Isi file ini adalah kode notebook Tugas5_RF_Depresi.ipynb yang dipindahkan ke dalam
fungsi, supaya bisa dipakai oleh website (app.py). Langkah, pengaturan model, dan
random_state sama persis dengan notebook, jadi angka di website sama dengan notebook.

Nomor di setiap judul bagian merujuk ke nomor bagian di notebook.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

# ============================================================== 0. Persiapan
RANDOM_STATE = 42
FOLDER_PROYEK = Path(__file__).resolve().parent
DATA_PATH = FOLDER_PROYEK / "Dataset" / "Student Depression Dataset.csv"

TARGET = "Depression"
LABEL_KELAS = {0: "Tidak depresi", 1: "Depresi"}
FITUR_UTAMA = ["Age", "Academic Pressure", "Financial Stress", "Work/Study Hours"]

NAMA_KOLOM_BARU = {
    "Have you ever had suicidal thoughts ?": "Suicidal Thoughts",
    "Family History of Mental Illness": "Family History",
}
KOLOM_DIBUANG = ["id", "Profession", "Work Pressure", "Job Satisfaction", "City", "Degree"]

# 3.2 Encoding: kolom dua pilihan -> 0/1, kolom berurutan -> ordinal
ENCODING = {
    "Gender": {"Male": 1, "Female": 0},
    "Suicidal Thoughts": {"Yes": 1, "No": 0},
    "Family History": {"Yes": 1, "No": 0},
    "Sleep Duration": {"Less than 5 hours": 1, "5-6 hours": 2, "7-8 hours": 3, "More than 8 hours": 4},
    "Dietary Habits": {"Unhealthy": 1, "Moderate": 2, "Healthy": 3},
}

# 7. Hasil hitungan manual minggu lalu (20 sampel), dari sheet 31_Ringkasan
HASIL_MANUAL = {"Model": "Manual Excel (20 sampel, 3 pohon)", "CV accuracy": 0.75, "CV F1": 0.6167,
                "Train accuracy": np.nan, "Test accuracy": 0.75, "Test precision": 1.0,
                "Test recall": 0.5, "Test F1": 0.6667, "Test ROC-AUC": np.nan}


# ============================================================== 1. Load data
def muat_data(path=DATA_PATH):
    """Baca CSV apa adanya (df_raw), lalu buat salinan dengan nama kolom yang disingkat (df)."""
    df_raw = pd.read_csv(path)
    df = df_raw.rename(columns=NAMA_KOLOM_BARU)
    return df_raw, df


# ============================================================== 2. Cek kualitas data
def ringkasan_kolom(df):
    """Padanan df.info(): tipe data, jumlah nilai terisi, dan jumlah nilai unik setiap kolom."""
    return pd.DataFrame({
        "Kolom": df.columns,
        "Tipe data": [str(tipe) for tipe in df.dtypes],
        "Terisi (non-null)": df.notna().sum().values,
        "Nilai unik": df.nunique().values,
    })


def tabel_nilai_kosong(df):
    """2.1 Kolom yang punya nilai kosong."""
    kosong = df.isna().sum()
    tabel = pd.DataFrame({"jumlah_kosong": kosong, "persen": (kosong / len(df) * 100).round(3)})
    return tabel[tabel["jumlah_kosong"] > 0]


def jumlah_duplikat(df):
    """2.1 Baris duplikat: (semua kolom, tanpa kolom id)."""
    return int(df.duplicated().sum()), int(df.drop(columns="id").duplicated().sum())


def distribusi_label(df):
    """2.3 Jumlah dan persentase setiap kelas Depression."""
    tabel = pd.DataFrame({
        "jumlah": df[TARGET].value_counts(),
        "persen": (df[TARGET].value_counts(normalize=True) * 100).round(2),
    })
    tabel.index = tabel.index.map({1: "1 = Depresi", 0: "0 = Tidak depresi"})
    return tabel


def batas_atas_iqr(nilai):
    q1, q3 = nilai.quantile([0.25, 0.75])
    return q3 + 1.5 * (q3 - q1)


def kota_jarang(df, batas=10):
    """2.4 Kategori City yang muncul kurang dari `batas` kali (kemungkinan salah input)."""
    frek_kota = df["City"].value_counts()
    return frek_kota[frek_kota < batas]


def tabel_temuan(df):
    """2.5 Semua masalah data dalam satu tabel, dasar keputusan preprocessing."""
    frek_kota = df["City"].value_counts()
    batas_atas_age = batas_atas_iqr(df["Age"])
    cek = {
        "Financial Stress kosong": df["Financial Stress"].isna(),
        "Academic Pressure = 0 (skala 1-5)": df["Academic Pressure"] == 0,
        "Study Satisfaction = 0 (skala 1-5)": df["Study Satisfaction"] == 0,
        "CGPA = 0": df["CGPA"] == 0,
        "Profession bukan Student": df["Profession"] != "Student",
        "Work Pressure tidak 0": df["Work Pressure"] != 0,
        "Job Satisfaction tidak 0": df["Job Satisfaction"] != 0,
        "Sleep Duration = Others": df["Sleep Duration"] == "Others",
        "Dietary Habits = Others": df["Dietary Habits"] == "Others",
        "Degree = Others": df["Degree"] == "Others",
        "City muncul < 10 kali": df["City"].map(frek_kota) < 10,
        f"Age > {batas_atas_age} (batas atas IQR)": df["Age"] > batas_atas_age,
    }
    tabel = pd.DataFrame({
        "Pengecekan": list(cek.keys()),
        "Jumlah baris": [int(m.sum()) for m in cek.values()],
    })
    tabel["Persen"] = (tabel["Jumlah baris"] / len(df) * 100).round(3)
    return tabel


# ============================================================== 3. Preprocessing
def bersihkan(df):
    """3.1 Cleaning. Mengembalikan (df_clean, tabel_log, d4).

    d4 adalah data setelah baris dibuang tetapi sebelum kolom dibuang, dipakai untuk
    mengecek bahwa Profession, Work Pressure, dan Job Satisfaction memang seragam.
    """
    log_cleaning = []

    def catat(langkah, sebelum, sesudah):
        log_cleaning.append({"Langkah": langkah,
                             "Baris sebelum": len(sebelum),
                             "Baris sesudah": len(sesudah),
                             "Dibuang": len(sebelum) - len(sesudah)})

    d0 = df.copy()

    d1 = d0.dropna(subset=["Financial Stress"])
    catat("1. Buang Financial Stress kosong", d0, d1)

    d2 = d1[d1["Profession"] == "Student"]
    catat("2. Buang Profession bukan Student", d1, d2)

    d3 = d2[(d2["Academic Pressure"] > 0) & (d2["Study Satisfaction"] > 0) & (d2["CGPA"] > 0)]
    catat("3. Buang nilai 0 di luar skala", d2, d3)

    d4 = d3[(d3["Sleep Duration"] != "Others") & (d3["Dietary Habits"] != "Others")]
    catat("4. Buang kategori Others", d3, d4)

    df_clean = d4.drop(columns=KOLOM_DIBUANG).reset_index(drop=True)
    return df_clean, pd.DataFrame(log_cleaning), d4


def encode(df_clean):
    """3.2 Ubah kolom teks menjadi angka. Tanpa normalisasi, sama seperti di Excel."""
    df_model = df_clean.copy()
    for kolom, peta in ENCODING.items():
        df_model[kolom] = df_model[kolom].map(peta)
    return df_model


def kelompok_fitur(df_model):
    """3.3 FITUR_LENGKAP (tanpa Suicidal Thoughts) dan FITUR_LENGKAP_ST (dengan Suicidal Thoughts)."""
    fitur_lengkap = [k for k in df_model.columns if k not in [TARGET, "Suicidal Thoughts"]]
    return fitur_lengkap, fitur_lengkap + ["Suicidal Thoughts"]


# ============================================================== 4. Agregasi
def tabel_depresi(data, kolom):
    """Jumlah mahasiswa, jumlah depresi, dan persen depresi untuk setiap nilai `kolom`."""
    tabel = (data.groupby(kolom, observed=True)[TARGET]
                 .agg(jumlah_mahasiswa="count", jumlah_depresi="sum", persen_depresi="mean")
                 .reset_index())
    tabel["persen_depresi"] = (tabel["persen_depresi"] * 100).round(2)
    return tabel


def tambah_kelompok(df_clean):
    """Binning Age dan Work/Study Hours supaya tabel agregasinya ringkas."""
    df_agg = df_clean.copy()
    df_agg["Kelompok Umur"] = pd.cut(df_agg["Age"], bins=[17, 21, 25, 29, 34, 60],
                                     labels=["18-21", "22-25", "26-29", "30-34", "35+"])
    df_agg["Kelompok Jam Belajar"] = pd.cut(df_agg["Work/Study Hours"], bins=[-1, 3, 6, 9, 12],
                                            labels=["0-3 jam", "4-6 jam", "7-9 jam", "10-12 jam"])
    return df_agg


def pivot_tekanan(df_agg):
    """4.3 Persen depresi untuk setiap kombinasi Academic Pressure x Financial Stress."""
    return (pd.pivot_table(df_agg, values=TARGET, index="Academic Pressure",
                           columns="Financial Stress", aggfunc="mean") * 100).round(1)


def profil_kelas(df_model, fitur):
    """4.4 Rata-rata setiap fitur untuk mahasiswa depresi vs tidak depresi."""
    profil = df_model.groupby(TARGET)[fitur].mean().T.round(2)
    profil.columns = ["Rata-rata tidak depresi (0)", "Rata-rata depresi (1)"]
    profil["Selisih"] = (profil["Rata-rata depresi (1)"] - profil["Rata-rata tidak depresi (0)"]).round(2)
    return profil


# ============================================================== 6. Modeling
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SKOR = ["accuracy", "precision", "recall", "f1", "roc_auc"]

NAMA_MODEL = {
    "A": "A: RF 3 pohon, kedalaman 3 (4 fitur)",
    "B": "B: RF 100 pohon (4 fitur)",
    "C": "C: RF 100 pohon, semua fitur tanpa Suicidal Thoughts",
    "D": "D: RF 100 pohon, semua fitur + Suicidal Thoughts",
}


def buat_model(kode):
    """Model A–D dengan pengaturan yang sama persis dengan notebook (belum dilatih)."""
    if kode == "A":  # 6.2: setting sama dengan hitungan manual di Excel
        return RandomForestClassifier(n_estimators=3, max_features=2, criterion="gini", max_depth=3,
                                      bootstrap=True, random_state=RANDOM_STATE)
    if kode == "B":  # 6.5: 100 pohon tanpa batas kedalaman
        return RandomForestClassifier(n_estimators=100, max_features=2, criterion="gini",
                                      bootstrap=True, random_state=RANDOM_STATE, n_jobs=-1)
    if kode in ("C", "D"):  # 8: uji leakage, semua fitur
        return RandomForestClassifier(n_estimators=100, criterion="gini", bootstrap=True,
                                      random_state=RANDOM_STATE, n_jobs=-1)
    raise ValueError(f"Kode model tidak dikenal: {kode}")


def fitur_model(kode, df_model):
    """Daftar fitur yang dipakai setiap model."""
    if kode in ("A", "B"):
        return list(FITUR_UTAMA)
    fitur_lengkap, fitur_lengkap_st = kelompok_fitur(df_model)
    return fitur_lengkap if kode == "C" else fitur_lengkap_st


def bagi_data(df_model):
    """6.1 Pembagian 80:20 dengan stratify. Indeksnya dipakai ulang oleh semua model."""
    y = df_model[TARGET]
    idx_latih, idx_uji = train_test_split(df_model.index, test_size=0.2, stratify=y,
                                          random_state=RANDOM_STATE)
    return idx_latih, idx_uji


def jalankan_cv(model, X, y):
    """Cross validation di data latih. Menghasilkan tabel per fold."""
    hasil = cross_validate(model, X, y, cv=CV, scoring=SKOR, return_train_score=True)
    per_fold = pd.DataFrame({s: hasil[f"test_{s}"] for s in SKOR})
    per_fold.insert(0, "Fold", [f"Fold {i + 1}" for i in range(len(per_fold))])
    per_fold["train_accuracy"] = hasil["train_accuracy"]
    return per_fold


def evaluasi_uji(model, X_latih, y_latih, X_uji, y_uji):
    """Latih ulang dengan seluruh data latih, lalu uji di data uji."""
    model.fit(X_latih, y_latih)
    pred = model.predict(X_uji)
    proba = model.predict_proba(X_uji)[:, 1]
    hasil = {
        "train_accuracy": accuracy_score(y_latih, model.predict(X_latih)),
        "test_accuracy": accuracy_score(y_uji, pred),
        "test_precision": precision_score(y_uji, pred),
        "test_recall": recall_score(y_uji, pred),
        "test_f1": f1_score(y_uji, pred),
        "test_roc_auc": roc_auc_score(y_uji, proba),
    }
    return hasil, pred


def baris_hasil(nama, cv, uji):
    """Satu baris tabel perbandingan model (bagian 7 dan 8)."""
    return {
        "Model": nama,
        "CV accuracy": cv["accuracy"].mean(),
        "CV F1": cv["f1"].mean(),
        "Train accuracy": uji["train_accuracy"],
        "Test accuracy": uji["test_accuracy"],
        "Test precision": uji["test_precision"],
        "Test recall": uji["test_recall"],
        "Test F1": uji["test_f1"],
        "Test ROC-AUC": uji["test_roc_auc"],
    }


def voting_pohon(model, X):
    """6.4 Prediksi setiap pohon dan hasil hard voting (kelas yang dipilih mayoritas pohon)."""
    pred_per_pohon = np.array([pohon.predict(np.asarray(X, dtype=float))
                               for pohon in model.estimators_]).astype(int)
    mayoritas = len(model.estimators_) // 2 + 1  # 3 pohon -> minimal 2 suara
    pred_hard = (pred_per_pohon.sum(axis=0) >= mayoritas).astype(int)
    return pred_per_pohon, pred_hard


def jalur_keputusan(pohon, x):
    """Ikuti satu pohon dari akar sampai daun untuk satu baris data `x`.

    Di setiap node: kalau nilai fitur <= threshold, ke cabang kiri; kalau tidak, ke kanan.
    """
    t = pohon.tree_
    x = np.asarray(x, dtype=np.float32)  # scikit-learn membandingkan nilai dalam float32
    node, langkah = 0, []
    while t.children_left[node] != -1:
        fitur, threshold = int(t.feature[node]), float(t.threshold[node])
        ke_kiri = bool(x[fitur] <= threshold)
        langkah.append({"node": node, "fitur": fitur, "nilai": float(x[fitur]),
                        "threshold": threshold, "ke_kiri": ke_kiri})
        node = int(t.children_left[node] if ke_kiri else t.children_right[node])
    nilai = t.value[node][0]
    proporsi = nilai / nilai.sum()
    return {"langkah": langkah, "daun": node, "p_depresi": float(proporsi[1]),
            "sampel": int(t.n_node_samples[node]), "kelas": int(np.argmax(proporsi))}


def prediksi(model, nilai):
    """Prediksi satu mahasiswa. `nilai` = dict {fitur: angka} untuk FITUR_UTAMA."""
    X = pd.DataFrame([nilai], columns=FITUR_UTAMA, dtype=float)
    per_pohon = [jalur_keputusan(pohon, X.values[0]) for pohon in model.estimators_]
    suara_depresi = sum(p["kelas"] for p in per_pohon)
    return {
        "p_depresi": float(model.predict_proba(X)[0, 1]),  # soft voting (cara scikit-learn)
        "kelas": int(model.predict(X)[0]),
        "per_pohon": per_pohon,
        "suara_depresi": suara_depresi,
        "kelas_hard": int(suara_depresi >= len(per_pohon) // 2 + 1),  # hard voting (cara Excel)
    }


# ============================================================== 9. Feature importance
def tabel_importance(model_c, X_uji, y_uji, fitur):
    """Gini importance (MDI) dan permutation importance untuk Model C."""
    # Notebook memakai n_jobs=-1. Hasilnya identik, tetapi tanpa n_jobs jauh lebih cepat di Windows.
    perm = permutation_importance(model_c, X_uji, y_uji, n_repeats=5, random_state=RANDOM_STATE)
    tabel = pd.DataFrame({
        "Fitur": fitur,
        "Gini importance (MDI)": model_c.feature_importances_,
        "Permutation importance": perm.importances_mean,
    }).sort_values("Permutation importance", ascending=False).reset_index(drop=True)
    tabel["Peringkat permutation"] = range(1, len(tabel) + 1)
    tabel["Peringkat MDI"] = tabel["Gini importance (MDI)"].rank(ascending=False).astype(int)
    tabel["Fitur utama?"] = tabel["Fitur"].isin(FITUR_UTAMA).map({True: "Ya", False: ""})
    return tabel
