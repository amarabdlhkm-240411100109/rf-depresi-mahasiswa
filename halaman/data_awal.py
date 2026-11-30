"""Notebook bagian 1 (Load data) dan 2 (Cek kualitas data)."""
import pandas as pd
import streamlit as st

import rf_depresi as rf
import tampilan as tp
from tampilan import angka

tp.judul_halaman("Data & cek kualitas", "1–2", "sheet 0_DataAsli dan 4_Cek_Data")
df_raw, df = tp.data_mentah()

# ---------------------------------------------------------------- 1. Load data
st.header("1. Load data")
st.markdown("Data dibaca apa adanya. `df_raw` disimpan tanpa diubah sebagai pembanding sebelum–sesudah, "
            "dan semua pekerjaan memakai salinannya, `df`.")
n_angka = df_raw.select_dtypes("number").shape[1]
tp.baris_metrik([
    ("Jumlah baris", angka(df_raw.shape[0]), None),
    ("Jumlah kolom", str(df_raw.shape[1]), None),
    ("Kolom angka", str(n_angka), None),
    ("Kolom teks", str(df_raw.shape[1] - n_angka), None),
])
st.dataframe(df_raw.head(100), height=280)
st.caption("100 baris pertama data asli (padanan `df.head()`).")

kiri, kanan = st.columns([3, 2], gap="large")
with kiri:
    st.markdown("**Tipe data setiap kolom** (padanan `df.info()`)")
    st.dataframe(rf.ringkasan_kolom(df_raw), hide_index=True, height=tp.tinggi_tabel(df_raw.shape[1]))
with kanan:
    st.markdown("**Nama kolom yang disingkat**")
    st.markdown("Kolom teks bertipe `object`. Dua nama kolom terlalu panjang, jadi namanya disingkat supaya "
                "kode lebih mudah dibaca. Isinya tidak berubah.")
    st.dataframe(pd.DataFrame({"Nama asli": list(rf.NAMA_KOLOM_BARU),
                               "Nama baru": list(rf.NAMA_KOLOM_BARU.values())}), hide_index=True)

# ---------------------------------------------------------------- 2. Cek kualitas data
st.header("2. Cek kualitas data")
st.markdown("Di Excel, pengecekan hanya dilakukan untuk 4 fitur. Di sini **semua kolom** dicek, karena setiap "
            "keputusan preprocessing harus punya bukti dari data. Prinsipnya: di tahap ini data hanya dilihat, "
            "belum diubah.")

st.subheader("2.1 Nilai kosong dan duplikat")
dup_semua, dup_tanpa_id = rf.jumlah_duplikat(df)
kiri, kanan = st.columns([3, 2], gap="large")
with kiri:
    kosong = rf.tabel_nilai_kosong(df).rename_axis("Kolom").reset_index()
    st.dataframe(kosong, hide_index=True, column_config={
        "jumlah_kosong": st.column_config.NumberColumn("Jumlah kosong", format="%d"),
        "persen": st.column_config.NumberColumn("Persen", format="%.3f%%"),
    })
    st.caption("Hanya kolom yang punya nilai kosong yang ditampilkan.")
with kanan:
    tp.baris_metrik([("Duplikat (semua kolom)", str(dup_semua), None),
                     ("Duplikat (tanpa id)", str(dup_tanpa_id), None)])

st.subheader("2.2 Statistik kolom angka")
st.dataframe(df.describe().T.round(2))

st.subheader("2.3 Distribusi label `Depression`")
kiri, kanan = st.columns([2, 3], gap="large", vertical_alignment="center")
with kiri:
    st.dataframe(rf.distribusi_label(df), column_config={
        "jumlah": st.column_config.NumberColumn("Jumlah", format="%d"),
        "persen": st.column_config.NumberColumn("Persen", format="%.2f%%"),
    })
with kanan:
    st.plotly_chart(tp.grafik_distribusi_label(df), config={"displayModeBar": False})

st.subheader("2.4 Isi kolom teks (kategorikal)")
kolom_teks = df.select_dtypes(exclude="number").columns.tolist()
kiri, kanan = st.columns(2, gap="large")
with kiri:
    pilihan = st.selectbox("Pilih kolom teks", kolom_teks,
                           format_func=lambda k: f"{k} ({df[k].nunique()} kategori)")
    isi = df[pilihan].value_counts().rename_axis(pilihan).reset_index(name="jumlah")
    st.dataframe(isi, hide_index=True, height=tp.tinggi_tabel(min(len(isi), 10)))
with kanan:
    st.markdown("Kolom `City` punya 52 kategori. Kategori yang sangat jarang perlu dicek, karena bisa jadi "
                "salah input:")
    jarang = rf.kota_jarang(df).rename_axis("City").reset_index(name="jumlah")
    st.dataframe(jarang, hide_index=True, height=tp.tinggi_tabel(min(len(jarang), 10)))

st.subheader("2.5 Tabel temuan")
st.markdown("Semua masalah dikumpulkan dalam satu tabel. Tabel ini menjadi dasar setiap keputusan di tahap "
            "preprocessing.")
temuan = rf.tabel_temuan(df)
st.dataframe(temuan, hide_index=True, height=tp.tinggi_tabel(len(temuan)), column_config={
    "Persen": st.column_config.NumberColumn("Persen", format="%.3f%%"),
})

st.subheader("2.6 Kesimpulan cek data")
st.markdown(
    "1. **Ukuran dan tipe kolom.** Ada 27.901 baris × 18 kolom: 10 kolom angka dan 8 kolom teks.\n"
    "2. **Nilai kosong dan duplikat.** Hanya Financial Stress yang punya nilai kosong, yaitu 3 baris "
    "(0,011%). Tidak ada baris duplikat.\n"
    "3. **Keseimbangan kelas.** 16.336 depresi (58,55%) dan 11.565 tidak depresi (41,45%). "
    "Ketidakseimbangannya ringan, jadi pembagian data memakai `stratify` supaya proporsinya sama di data "
    "latih dan data uji.\n"
    "4. **Nilai tidak masuk akal.** Academic Pressure dan Study Satisfaction berskala 1–5, tetapi ada yang "
    "bernilai 0. CGPA juga ada yang 0. Umur tertinggi 59 tahun, padahal 75% mahasiswa berumur 30 tahun "
    "atau kurang.\n"
    "5. **Kolom yang hampir seragam.** Work Pressure dan Job Satisfaction hampir semuanya 0, dan Profession "
    "99,9% berisi \"Student\". Kolom seperti ini tidak bisa membedakan mahasiswa yang depresi dan yang "
    "tidak, jadi tidak berguna untuk model.\n"
    "6. **Salah input.** Ada 26 baris City yang berisi nama orang (\"Saanvi\", \"Harsha\"), angka "
    "(\"3.0\"), atau nama jenjang kuliah (\"M.Tech\").\n"
    "7. **Kolom id.** Hanya nomor identitas, bukan karakteristik mahasiswa. Kalau ikut dipakai, model bisa "
    "mempelajari pola kebetulan dari nomor urut, jadi kolom ini dibuang."
)
