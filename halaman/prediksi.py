"""Prediksi interaktif dengan Model A, model yang dipilih notebook untuk UI (bagian 10).

Setiap pohon ditelusuri dari akar sampai daun, lalu suaranya digabung, sama seperti
hitungan manual di sheet P1–P3 dan Voting.
"""
import pandas as pd
import streamlit as st

import rf_depresi as rf
import tampilan as tp
from tampilan import angka, persen

tp.judul_halaman("Prediksi dengan Model A", "6.4 dan 10", "sheet P1–P3 dan Voting")
hasil_a = tp.model_terlatih("A")
model_a = hasil_a["model"]
df_model = tp.data_model()
agg = tp.tabel_agregasi()
w = tp.warna()

st.markdown("Geser nilai keempat fitur utama. Model A (Random Forest 3 pohon, kedalaman 3) langsung menghitung "
            "ulang: setiap pohon menelusuri aturannya dari akar sampai daun, lalu suara ketiga pohon digabung.")


def batas(kolom):
    return int(df_model[kolom].min()), int(df_model[kolom].max()), int(df_model[kolom].median())


kiri, kanan = st.columns([2, 3], gap="large")
with kiri:
    with st.container(border=True):
        st.markdown("**Data mahasiswa**")
        bawah, atas, tengah = batas("Age")
        umur = st.slider("Umur (Age)", bawah, atas, tengah, format="%d tahun",
                         help=f"Rentang di data bersih: {bawah}–{atas} tahun. Nilai awal = median.")
        bawah, atas, tengah = batas("Academic Pressure")
        tekanan_akademik = st.slider("Tekanan akademik (Academic Pressure)", bawah, atas, tengah,
                                     help="Skala 1 (sangat rendah) sampai 5 (sangat tinggi).")
        bawah, atas, tengah = batas("Financial Stress")
        tekanan_keuangan = st.slider("Tekanan keuangan (Financial Stress)", bawah, atas, tengah,
                                     help="Skala 1 (sangat rendah) sampai 5 (sangat tinggi).")
        bawah, atas, tengah = batas("Work/Study Hours")
        jam_belajar = st.slider("Jam belajar/kerja per hari (Work/Study Hours)", bawah, atas, tengah,
                                format="%d jam", help=f"Rentang di data bersih: {bawah}–{atas} jam.")

nilai = {"Age": umur, "Academic Pressure": tekanan_akademik, "Financial Stress": tekanan_keuangan,
         "Work/Study Hours": jam_belajar}
hasil = rf.prediksi(model_a, nilai)
kelas = hasil["kelas"]

with kanan:
    with st.container(border=True):
        st.caption("Prediksi Model A")
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:0.6rem;font-size:2.1rem;font-weight:600;'
            f'line-height:1.25;margin-bottom:0.25rem">'
            f'<span style="display:inline-block;width:0.9rem;height:0.9rem;border-radius:50%;'
            f'background:{w["kelas"][kelas]}"></span>{rf.LABEL_KELAS[kelas]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"Probabilitas depresi **{angka(hasil['p_depresi'], 2)}**, yaitu rata-rata probabilitas "
                    f"dari ketiga pohon (*soft voting*, cara scikit-learn).")
        st.plotly_chart(tp.grafik_probabilitas(hasil["p_depresi"]), config={"displayModeBar": False})
        suara = hasil["suara_depresi"]
        st.markdown(f"**{suara} dari 3 pohon** memilih Depresi, jadi *hard voting* (cara Excel, minimal 2 dari 3) "
                    f"menghasilkan **{rf.LABEL_KELAS[hasil['kelas_hard']]}**.")
        if hasil["kelas_hard"] != kelas:
            st.caption("Untuk input ini hard voting dan soft voting berbeda. Ini terjadi kalau pohon-pohonnya tidak "
                       "sepakat dan tingkat keyakinannya berbeda (lihat bagian 6.4).")
    st.caption(f"Akurasi Model A di data uji {persen(hasil_a['uji']['test_accuracy'] * 100)}: kira-kira 1 dari 4 "
               "prediksi masih salah. Recall depresinya tinggi, jadi model lebih sering salah menandai mahasiswa "
               "yang sehat daripada melewatkan yang depresi.")

# ---------------------------------------------------------------- suara setiap pohon
st.subheader("Suara setiap pohon")
for nomor, (kolom, pohon) in enumerate(zip(st.columns(3, gap="medium"), hasil["per_pohon"]), start=1):
    with kolom.container(border=True):
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:0.45rem;font-weight:600">Pohon {nomor} →'
            f'<span style="display:inline-block;width:0.65rem;height:0.65rem;border-radius:50%;'
            f'background:{w["kelas"][pohon["kelas"]]}"></span>{rf.LABEL_KELAS[pohon["kelas"]]}</div>',
            unsafe_allow_html=True,
        )
        langkah = []
        for i, cabang in enumerate(pohon["langkah"], start=1):
            fitur = rf.FITUR_UTAMA[cabang["fitur"]]
            tanda, arah = ("≤", "ya, ke kiri") if cabang["ke_kiri"] else (">", "tidak, ke kanan")
            langkah.append(f"{i}. {fitur} = {angka(cabang['nilai'])} {tanda} {angka(cabang['threshold'], 1)} "
                           f"({arah})")
        st.markdown("\n".join(langkah))
        st.caption(f"Daun: {angka(pohon['sampel'])} sampel, P(depresi) = {angka(pohon['p_depresi'], 2)}")

st.markdown("**Jalur di dalam pohon** (jalur yang dilalui input ditebalkan)")
for tab, pohon_sklearn, pohon in zip(st.tabs(["Pohon 1", "Pohon 2", "Pohon 3"]), model_a.estimators_,
                                     hasil["per_pohon"]):
    with tab:
        jalur = [cabang["node"] for cabang in pohon["langkah"]] + [pohon["daun"]]
        st.graphviz_chart(tp.pohon_ke_dot(pohon_sklearn, rf.FITUR_UTAMA, jalur), width="stretch")

# ---------------------------------------------------------------- bandingkan dengan data
st.subheader("Bandingkan dengan data")
kelompok = rf.tambah_kelompok(pd.DataFrame([nilai])).iloc[0]
baris = []
for fitur, nama_agregasi, kunci, nilai_input in [
    ("Academic Pressure", "Academic Pressure", float(tekanan_akademik), str(tekanan_akademik)),
    ("Financial Stress", "Financial Stress", float(tekanan_keuangan), str(tekanan_keuangan)),
    ("Age", "Kelompok Umur", kelompok["Kelompok Umur"], f"{umur} tahun"),
    ("Work/Study Hours", "Kelompok Jam Belajar", kelompok["Kelompok Jam Belajar"], f"{jam_belajar} jam"),
]:
    tabel = agg[nama_agregasi]
    cocok = tabel[tabel[nama_agregasi] == kunci].iloc[0]
    baris.append({"Fitur": fitur, "Input": nilai_input,
                  "Kelompok di data": tp.label_kategori([cocok[nama_agregasi]])[0],
                  "Jumlah mahasiswa": int(cocok["jumlah_mahasiswa"]), "% depresi": float(cocok["persen_depresi"])})
st.markdown(f"Persentase mahasiswa yang depresi di dataset untuk kelompok yang sama dengan input, dilihat satu "
            f"fitur pada satu waktu (tabel agregasi bagian 4.1). Rata-rata keseluruhan: "
            f"**{persen(df_model[rf.TARGET].mean() * 100)}**. Model menggabungkan keempat fitur sekaligus, jadi "
            f"hasilnya bisa berbeda dari tabel ini.")
st.dataframe(pd.DataFrame(baris), hide_index=True, column_config={
    "Jumlah mahasiswa": st.column_config.NumberColumn(format="%d"),
    "% depresi": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%", width="large"),
})

st.info(tp.TEKS_DISCLAIMER, icon=":material/info:")
