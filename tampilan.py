"""Bagian bersama untuk semua halaman website.

- Cache: data dan model dihitung sekali, lalu dipakai ulang oleh semua halaman.
- Format angka gaya Indonesia (koma untuk desimal, titik untuk ribuan).
- Warna dan grafik Plotly, supaya semua grafik seragam.
"""
from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import rf_depresi as rf


# ============================================================== Format angka
def angka(x, desimal=0):
    """1234.5 -> '1.234,5'."""
    teks = f"{x:,.{desimal}f}"
    return teks.replace(",", "#").replace(".", ",").replace("#", ".")


def persen(x, desimal=1):
    """x dalam skala 0-100: 58.53 -> '58,5%'."""
    return f"{angka(x, desimal)}%"


def label_kategori(nilai):
    """Level skala 1.0 ditampilkan sebagai '1'; nilai lain dibiarkan apa adanya."""
    return [str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)
            for v in nilai]


# ============================================================== Data dan model (cache)
def pastikan_dataset_ada():
    if not rf.DATA_PATH.exists():
        st.error(f"Dataset tidak ditemukan di `{rf.DATA_PATH}`. Letakkan file "
                 "**Student Depression Dataset.csv** di folder `Dataset/`, lalu muat ulang halaman.")
        st.stop()


@st.cache_data(show_spinner="Membaca dataset…")
def data_mentah():
    """(df_raw, df): data asli dan salinannya dengan nama kolom yang disingkat."""
    return rf.muat_data()


@st.cache_data(show_spinner=False)
def data_bersih():
    """(df_clean, tabel_log, d4) dari bagian 3.1."""
    _, df = data_mentah()
    return rf.bersihkan(df)


@st.cache_data(show_spinner=False)
def data_model():
    """df_model: data bersih yang sudah di-encode."""
    df_clean, _, _ = data_bersih()
    return rf.encode(df_clean)


@st.cache_data(show_spinner=False)
def data_agregasi():
    """df_agg: data bersih + Kelompok Umur dan Kelompok Jam Belajar."""
    df_clean, _, _ = data_bersih()
    return rf.tambah_kelompok(df_clean)


@st.cache_data(show_spinner=False)
def data_split():
    """(idx_latih, idx_uji) dari pembagian 80:20."""
    return rf.bagi_data(data_model())


@st.cache_resource(show_spinner="Melatih model…")
def model_terlatih(kode):
    """Model `kode` (A–D) yang sudah dilatih di data latih, beserta hasilnya di data uji."""
    df_model = data_model()
    idx_latih, idx_uji = data_split()
    fitur = rf.fitur_model(kode, df_model)
    y = df_model[rf.TARGET]
    model = rf.buat_model(kode)
    uji, pred = rf.evaluasi_uji(model, df_model.loc[idx_latih, fitur], y.loc[idx_latih],
                                df_model.loc[idx_uji, fitur], y.loc[idx_uji])
    return {"model": model, "uji": uji, "pred": pred, "fitur": fitur}


@functools.lru_cache(maxsize=1)
def versi_kode():
    """Sidik jari rf_depresi.py + dataset. Kalau salah satunya berubah, cache di disk dihitung ulang."""
    sidik = hashlib.sha256()
    for path in (Path(rf.__file__), rf.DATA_PATH):
        sidik.update(path.read_bytes())
    return sidik.hexdigest()[:12]


def _cache_disk_bisa_ditulis():
    """Cek folder cache Streamlit (~/.streamlit/cache) bisa ditulis. Di server seperti Snowflake belum tentu bisa."""
    folder = Path.home() / ".streamlit" / "cache"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tes = folder / ".tes_tulis"
        tes.write_bytes(b"")
        tes.unlink()
        return True
    except OSError:
        return False


SIMPAN_KE_DISK = "disk" if _cache_disk_bisa_ditulis() else None


def _ke_python(tabel):
    """DataFrame -> dict berisi tipe bawaan Python, supaya aman disimpan di cache disk."""
    return {k: [v.item() if hasattr(v, "item") else v for v in tabel[k]] for k in tabel.columns}


# Cross validation dan permutation importance butuh beberapa detik, jadi hasilnya disimpan
# di disk (persist="disk", kalau bisa ditulis). Setelah dihitung sekali, halaman langsung tampil walau server
# dijalankan ulang. Argumen `versi` hanya kunci cache.
@st.cache_data(persist=SIMPAN_KE_DISK, show_spinner="Menjalankan 5-fold cross validation… "
                                            "Hanya sekali, setelah itu hasilnya disimpan.")
def _hasil_cv(kode, versi):
    df_model = data_model()
    idx_latih, _ = data_split()
    fitur = rf.fitur_model(kode, df_model)
    per_fold = rf.jalankan_cv(rf.buat_model(kode), df_model.loc[idx_latih, fitur],
                              df_model.loc[idx_latih, rf.TARGET])
    return _ke_python(per_fold)


def hasil_cv(kode):
    """Tabel cross validation per fold untuk model `kode` (A–D)."""
    return pd.DataFrame(_hasil_cv(kode, versi_kode()))


@st.cache_data(persist=SIMPAN_KE_DISK, show_spinner="Menghitung permutation importance… "
                                            "Hanya sekali, setelah itu hasilnya disimpan.")
def _tabel_importance(versi):
    c = model_terlatih("C")
    df_model = data_model()
    _, idx_uji = data_split()
    tabel = rf.tabel_importance(c["model"], df_model.loc[idx_uji, c["fitur"]],
                                df_model.loc[idx_uji, rf.TARGET], c["fitur"])
    return _ke_python(tabel)


def tabel_importance():
    """Tabel feature importance Model C (bagian 9)."""
    return pd.DataFrame(_tabel_importance(versi_kode()))


URUTAN_KATEGORI = {
    "Sleep Duration": ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"],
    "Dietary Habits": ["Unhealthy", "Moderate", "Healthy"],
}
FITUR_AGREGASI = ["Academic Pressure", "Financial Stress", "Kelompok Umur", "Kelompok Jam Belajar",
                  "Gender", "Sleep Duration", "Dietary Habits", "Family History", "Suicidal Thoughts"]


@st.cache_data(show_spinner=False)
def tabel_agregasi():
    """Tabel persen depresi untuk setiap fitur (bagian 4.1 dan 4.2), urutan kategori dirapikan."""
    df_agg = data_agregasi()
    hasil = {}
    for kolom in FITUR_AGREGASI:
        tabel = rf.tabel_depresi(df_agg, kolom)
        if kolom in URUTAN_KATEGORI:
            tabel = tabel.set_index(kolom).loc[URUTAN_KATEGORI[kolom]].reset_index()
        hasil[kolom] = tabel
    return hasil


@st.cache_data(show_spinner=False)
def korelasi():
    """Korelasi Pearson semua fitur (termasuk Suicidal Thoughts) dan label (bagian 5.6)."""
    df_model = data_model()
    _, fitur_lengkap_st = rf.kelompok_fitur(df_model)
    return df_model[fitur_lengkap_st + [rf.TARGET]].corr()


# ============================================================== Warna
# Biru = tidak depresi, oranye = depresi (sama seperti grafik di notebook), ungu = aksen.
# Palet sudah dicek aman untuk buta warna, dengan langkah terpisah untuk mode gelap.
PALET = {
    "terang": {
        "kelas": {0: "#257de0", 1: "#f47230"},
        "aksen": "#6a4ce2",
        "redup": "#c2c2c2",
        "teks": "#191919",
        "teks2": "#666666",
        "garis": "#c2c2c2",
        "permukaan": "#ffffff",
        "skala_oranye": [[0, "#fff3eb"], [0.2, "#fdd6bd"], [0.4, "#f9ae80"], [0.6, "#f47230"],
                         [0.8, "#c9531a"], [1, "#8f360c"]],
        "skala_biru": [[0, "#e6f1fe"], [0.2, "#b6d5f8"], [0.4, "#6aabf1"], [0.6, "#257de0"],
                       [0.8, "#1757ac"], [1, "#0e3d7e"]],
        "skala_divergen": [[0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f29a9a"],
                           [1, "#c0292a"]],
    },
    "gelap": {
        "kelas": {0: "#338ced", 1: "#e76624"},
        "aksen": "#9887ef",
        "redup": "#5c5c5c",
        "teks": "#efefef",
        "teks2": "#9c9c9c",
        "garis": "#474747",
        "permukaan": "#0e1117",
        "skala_oranye": [[0, "#2b1d15"], [0.2, "#5a2d16"], [0.4, "#8c401a"], [0.6, "#c4551d"],
                         [0.8, "#ec6d2c"], [1, "#ffa46e"]],
        "skala_biru": [[0, "#0f1f33"], [0.2, "#0f3a73"], [0.4, "#1757ac"], [0.6, "#2370cd"],
                       [0.8, "#338ced"], [1, "#84b9f3"]],
        "skala_divergen": [[0, "#338ced"], [0.25, "#1d4a80"], [0.5, "#383838"], [0.75, "#8a3333"],
                           [1, "#eb6263"]],
    },
}


def warna():
    """Palet untuk tema yang sedang aktif (terang/gelap)."""
    return PALET["gelap" if st.context.theme.type == "dark" else "terang"]


def _campur(warna_a, warna_b, porsi_a):
    """Campur dua warna hex. porsi_a = 1 berarti 100% warna_a."""
    a = [int(warna_a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(warna_b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x * porsi_a + y * (1 - porsi_a)):02x}" for x, y in zip(a, b))


# ============================================================== Grafik
def _tata_letak(fig, tinggi, judul=None, legenda=False):
    fig.update_layout(
        height=tinggi,
        margin=dict(l=8, r=8, t=64 if judul else 28, b=8),
        separators=",.",  # format angka Indonesia di sumbu, label, dan tooltip
        showlegend=legenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title_text=""),
        barcornerradius=4,
    )
    if judul:
        fig.update_layout(title=dict(text=judul, x=0, xanchor="left", y=0.98, yanchor="top",
                                     font=dict(size=15)))
    return fig


def grafik_persen_depresi(tabel, kolom, rata_rata, judul=None, tinggi=300):
    """Kolom persen depresi per level fitur, dengan garis rata-rata keseluruhan (bagian 5.2)."""
    w = warna()
    fig = go.Figure(go.Bar(
        x=label_kategori(tabel[kolom]), y=tabel["persen_depresi"], marker_color=w["kelas"][1],
        text=[persen(p, 0) for p in tabel["persen_depresi"]], textposition="outside", cliponaxis=False,
        customdata=np.column_stack([tabel["jumlah_depresi"], tabel["jumlah_mahasiswa"]]),
        hovertemplate=(kolom + " %{x}<br>%{y:.1f}% depresi<br>"
                       "%{customdata[0]:,} dari %{customdata[1]:,} mahasiswa<extra></extra>"),
    ))
    fig.add_hline(y=rata_rata, line_dash="dot", line_width=1.5, line_color=w["teks2"],
                  annotation_text=f"rata-rata<br>{persen(rata_rata)}", annotation_position="right",
                  annotation_font=dict(size=11, color=w["teks2"]))
    fig.update_yaxes(range=[0, 100], ticksuffix="%", title=None)
    fig.update_xaxes(type="category", title=kolom)
    fig.update_layout(bargap=0.45)
    _tata_letak(fig, tinggi, judul)
    fig.update_layout(margin=dict(r=72))
    return fig


def grafik_segmen(bagian, tinggi=96, garis_tengah=False):
    """Satu batang yang dibagi menjadi beberapa bagian. bagian = [(nama, nilai, warna), ...]."""
    w = warna()
    total = sum(nilai for _, nilai, _ in bagian)
    fig = go.Figure()
    for nama, nilai, warna_bagian in bagian:
        porsi = nilai / total * 100
        fig.add_bar(
            x=[nilai], y=[""], orientation="h", name=nama, marker_color=warna_bagian,
            marker_line=dict(color=w["permukaan"], width=2),
            text=[f"{nama} · {persen(porsi)}"], textposition="inside", insidetextanchor="start",
            textfont=dict(color="#ffffff", size=13),
            hovertemplate=f"{nama}: {angka(nilai) if total > 1 else angka(nilai, 2)} "
                          f"({persen(porsi)})<extra></extra>",
        )
    if garis_tengah:
        fig.add_vline(x=total / 2, line_width=1.5, line_dash="dot", line_color=w["teks"],
                      annotation_text="ambang 0,5", annotation_position="bottom",
                      annotation_font=dict(size=11, color=w["teks2"]))
    fig.update_layout(barmode="stack", bargap=0.1, uniformtext=dict(minsize=11, mode="hide"))
    fig.update_xaxes(visible=False, range=[0, total])
    fig.update_yaxes(visible=False)
    _tata_letak(fig, tinggi, legenda=True)
    # Urutan legenda = urutan bagian di batang (Plotly membaliknya untuk batang bertumpuk)
    fig.update_layout(margin=dict(t=32, b=24 if garis_tengah else 4), legend_traceorder="normal")
    return fig


def grafik_distribusi_label(df):
    w = warna()
    jumlah = df[rf.TARGET].value_counts()
    return grafik_segmen([(rf.LABEL_KELAS[1], int(jumlah[1]), w["kelas"][1]),
                          (rf.LABEL_KELAS[0], int(jumlah[0]), w["kelas"][0])])


def grafik_probabilitas(p_depresi):
    w = warna()
    return grafik_segmen([(rf.LABEL_KELAS[1], p_depresi, w["kelas"][1]),
                          (rf.LABEL_KELAS[0], 1 - p_depresi, w["kelas"][0])],
                         tinggi=116, garis_tengah=True)


def grafik_sebaran(df, kolom, judul=None, tinggi=300):
    """Jumlah mahasiswa per nilai `kolom`, dipisah per kelas (countplot, bagian 5.3)."""
    w = warna()
    hitung = df.groupby([kolom, rf.TARGET]).size().unstack(fill_value=0)
    fig = go.Figure()
    for kelas in (0, 1):
        fig.add_bar(x=label_kategori(hitung.index), y=hitung[kelas], name=rf.LABEL_KELAS[kelas],
                    marker_color=w["kelas"][kelas],
                    hovertemplate=(kolom + " %{x}<br>" + rf.LABEL_KELAS[kelas]
                                   + ": %{y:,} mahasiswa<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_xaxes(type="category", title=kolom)
    fig.update_yaxes(title="Jumlah mahasiswa")
    return _tata_letak(fig, tinggi, judul, legenda=True)


def grafik_histogram(df, kolom, lebar_bin, judul=None, tinggi=300):
    """Histogram `kolom` per kelas, batang berdampingan (bagian 5.3)."""
    w = warna()
    fig = go.Figure()
    for kelas in (0, 1):
        fig.add_histogram(x=df.loc[df[rf.TARGET] == kelas, kolom], name=rf.LABEL_KELAS[kelas],
                          marker_color=w["kelas"][kelas],
                          xbins=dict(start=df[kolom].min() - 0.5, end=df[kolom].max() + 0.5, size=lebar_bin),
                          hovertemplate=(kolom + " %{x}<br>" + rf.LABEL_KELAS[kelas]
                                         + ": %{y:,} mahasiswa<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.15, bargroupgap=0.05)
    fig.update_xaxes(title=kolom)
    fig.update_yaxes(title="Jumlah mahasiswa")
    return _tata_letak(fig, tinggi, judul, legenda=True)


def grafik_boxplot(df, kolom, judul=None, tinggi=340):
    """Boxplot `kolom` per kelas (bagian 5.4)."""
    w = warna()
    fig = go.Figure()
    for kelas in (0, 1):
        fig.add_box(y=df.loc[df[rf.TARGET] == kelas, kolom], name=rf.LABEL_KELAS[kelas],
                    marker_color=w["kelas"][kelas], boxpoints="outliers", line_width=1.5, marker_size=5)
    fig.update_yaxes(title=kolom)
    return _tata_letak(fig, tinggi, judul)


def grafik_heatmap(matriks, skala, zmin, zmax, format_teks, judul_x, judul_y, hover,
                   judul_warna=None, judul=None, tinggi=380):
    """Heatmap dengan angka di setiap sel. Baris pertama di atas, sama seperti seaborn."""
    fig = go.Figure(go.Heatmap(
        z=matriks.values, x=label_kategori(matriks.columns), y=label_kategori(matriks.index),
        colorscale=skala, zmin=zmin, zmax=zmax, texttemplate=format_teks, xgap=2, ygap=2,
        colorbar=dict(title=dict(text=judul_warna, side="right"), thickness=12, outlinewidth=0),
        hovertemplate=f"{judul_y} %{{y}} · {judul_x} %{{x}}<br>{hover}<extra></extra>",
    ))
    fig.update_xaxes(title=judul_x, type="category", showgrid=False)
    fig.update_yaxes(title=judul_y, type="category", autorange="reversed", showgrid=False)
    return _tata_letak(fig, tinggi, judul)


def grafik_confusion(cm, judul=None, tinggi=330):
    label = [rf.LABEL_KELAS[0], rf.LABEL_KELAS[1]]
    fig = grafik_heatmap(pd.DataFrame(cm, index=label, columns=label), warna()["skala_biru"], 0,
                         int(cm.max()), "%{z:,}", "Prediksi", "Label asli", "%{z:,} mahasiswa",
                         judul=judul, tinggi=tinggi)
    fig.update_traces(showscale=False, textfont=dict(size=16))
    return fig


def grafik_importance(tabel, kolom, judul=None, tinggi=380):
    """Bar horizontal feature importance; 4 fitur utama diberi warna aksen (bagian 9)."""
    w = warna()
    data = tabel.sort_values(kolom)
    utama = data["Fitur"].isin(rf.FITUR_UTAMA)
    fig = go.Figure()
    for nama, mask, warna_bagian in (("4 fitur utama", utama, w["aksen"]), ("Fitur lain", ~utama, w["redup"])):
        bagian = data[mask]
        fig.add_bar(x=bagian[kolom], y=bagian["Fitur"], orientation="h", name=nama,
                    marker_color=warna_bagian, text=[angka(v, 3) for v in bagian[kolom]],
                    textposition="outside", cliponaxis=False,
                    hovertemplate="%{y}: %{x:.4f}<extra></extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=list(data["Fitur"]), title=None)
    terkecil, terbesar = min(0.0, data[kolom].min()), data[kolom].max()
    rentang = terbesar - terkecil
    # Kalau ada nilai negatif, beri ruang di kiri supaya labelnya tidak menimpa nama fitur
    kiri = terkecil - 0.3 * rentang if terkecil < 0 else 0
    fig.update_xaxes(title=kolom, zeroline=True, zerolinecolor=w["garis"], range=[kiri, terbesar + 0.12 * rentang])
    fig.update_layout(barmode="overlay", bargap=0.35)
    _tata_letak(fig, tinggi, judul, legenda=True)
    fig.update_layout(margin=dict(r=48))
    return fig


def pohon_ke_dot(pohon, nama_fitur, jalur=None):
    """Ubah satu pohon keputusan menjadi teks DOT (Graphviz).

    Warna node mengikuti kelas mayoritas: makin pekat, makin murni. Kalau `jalur` (daftar
    nomor node) diberikan, jalur itu ditebalkan; dipakai di halaman Prediksi.
    """
    w = warna()
    t = pohon.tree_
    jalur = set(jalur or [])
    baris = [
        "digraph pohon {",
        'graph [bgcolor="transparent", ranksep=0.35, nodesep=0.2];',
        f'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
        f'color="{w["garis"]}", fontcolor="{w["teks"]}", penwidth=1];',
        f'edge [fontname="Helvetica", fontsize=10, color="{w["garis"]}", fontcolor="{w["teks2"]}", '
        f'arrowsize=0.6];',
    ]
    for i in range(t.node_count):
        nilai = t.value[i][0]
        proporsi = nilai / nilai.sum()
        kelas = int(np.argmax(proporsi))
        kemurnian = abs(proporsi[1] - proporsi[0])  # 0 = seimbang, 1 = satu kelas saja
        daun = t.children_left[i] == -1
        teks = [] if daun else [f"{nama_fitur[t.feature[i]]} ≤ {angka(t.threshold[i], 1)}"]
        teks += [f"gini = {angka(t.impurity[i], 3)}", f"sampel = {angka(t.n_node_samples[i])}",
                 f"P(depresi) = {angka(proporsi[1], 2)}", f"kelas = {rf.LABEL_KELAS[kelas]}"]
        label = "\\n".join(teks)  # \n = ganti baris di dalam label Graphviz
        atribut = [f'label="{label}"',
                   f'fillcolor="{_campur(w["kelas"][kelas], w["permukaan"], 0.12 + 0.5 * kemurnian)}"']
        if jalur and i in jalur:
            atribut += ["penwidth=2.5", f'color="{w["teks"]}"']
        elif jalur:
            atribut += [f'fontcolor="{w["teks2"]}"']
        baris.append(f"{i} [{', '.join(atribut)}];")
        if not daun:
            for anak, keterangan in ((t.children_left[i], "ya"), (t.children_right[i], "tidak")):
                atribut_panah = [f'label=" {keterangan}"'] if i == 0 else []
                if i in jalur and anak in jalur:
                    atribut_panah += ["penwidth=2.5", f'color="{w["aksen"]}"']
                baris.append(f"{i} -> {anak} [{', '.join(atribut_panah)}];")
    baris.append("}")
    return "\n".join(baris)


# ============================================================== Komponen halaman
TEKS_DISCLAIMER = (
    "Website ini dibuat untuk tugas kuliah tentang Random Forest. Prediksinya hanya menggambarkan "
    "pola di dataset, yang menurut Washton dkk. (2026) bersifat sintetis, dan **bukan diagnosis**. "
    "Kalau kamu merasa tertekan dalam waktu lama, bicarakan dengan konselor kampus, psikolog, atau "
    "tenaga kesehatan. Dalam keadaan darurat, segera datang ke IGD terdekat."
)


def judul_halaman(judul, bagian, excel=None):
    st.title(judul)
    keterangan = f"Notebook bagian {bagian}"
    if excel:
        keterangan += f" · Padanan Excel: {excel}"
    st.caption(keterangan)


def interpretasi(teks):
    with st.container(border=True):
        st.markdown(":material/lightbulb: **Interpretasi**\n\n" + teks)


def baris_metrik(daftar):
    """daftar = [(label, nilai, keterangan_bantuan), ...], ditampilkan berdampingan."""
    for kolom, (label, nilai, bantuan) in zip(st.columns(len(daftar)), daftar):
        kolom.metric(label, nilai, help=bantuan, border=True)


def metrik_uji(uji):
    """Enam metrik hasil evaluasi_uji() dalam satu baris."""
    baris_metrik([
        ("Akurasi latih", angka(uji["train_accuracy"], 3), "Akurasi di data latih. Jauh di atas akurasi uji = overfitting."),
        ("Akurasi uji", angka(uji["test_accuracy"], 3), "Persentase prediksi yang benar di data uji."),
        ("Precision", angka(uji["test_precision"], 3), "Dari semua yang diprediksi depresi, berapa yang benar-benar depresi."),
        ("Recall", angka(uji["test_recall"], 3), "Dari semua yang benar-benar depresi, berapa yang berhasil ditemukan."),
        ("F1", angka(uji["test_f1"], 3), "Rata-rata harmonik precision dan recall."),
        ("ROC-AUC", angka(uji["test_roc_auc"], 3), "Seberapa baik model menaruh mahasiswa depresi di atas yang tidak depresi."),
    ])


KONFIG_ANGKA = {k: st.column_config.NumberColumn(k, format="%.4f") for k in
                ["CV accuracy", "CV F1", "Train accuracy", "Test accuracy", "Test precision",
                 "Test recall", "Test F1", "Test ROC-AUC", "accuracy", "precision", "recall", "f1",
                 "roc_auc", "train_accuracy"]}


def tinggi_tabel(jumlah_baris):
    """Tinggi st.dataframe (piksel) supaya semua baris tampil tanpa scroll."""
    return 35 * (jumlah_baris + 1) + 3


def tabel_depresi(tabel, kolom):
    """Tabel agregasi dengan batang kecil di kolom persen depresi."""
    data = tabel.copy()
    data[kolom] = label_kategori(data[kolom])
    st.dataframe(data, hide_index=True, height=tinggi_tabel(len(data)), column_config={
        kolom: st.column_config.TextColumn(kolom.replace("Kelompok ", "")),
        "jumlah_mahasiswa": st.column_config.NumberColumn("Mahasiswa", format="%d", width="small"),
        "jumlah_depresi": st.column_config.NumberColumn("Depresi", format="%d", width="small"),
        "persen_depresi": st.column_config.ProgressColumn("% depresi", min_value=0, max_value=100,
                                                          format="%.2f%%", width="medium"),
    })


def tabel_markdown(tabel, desimal=4):
    """Tabel kecil sebagai Markdown: angka rata kanan, sel kosong (NaN) ditampilkan sebagai '–'.

    `desimal` bisa satu angka untuk semua kolom, atau dict {kolom: jumlah desimal}.
    """
    def sel(nilai, kolom):
        if pd.isna(nilai):
            return "–"
        if isinstance(nilai, (float, np.floating)):
            d = desimal.get(kolom, 4) if isinstance(desimal, dict) else desimal
            return f"{nilai:.{d}f}"
        return str(nilai)

    kolom = list(tabel.columns)
    baris = ["| " + " | ".join(kolom) + " |",
             "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(tabel[k]) else "---" for k in kolom) + "|"]
    baris += ["| " + " | ".join(sel(isi[k], k) for k in kolom) + " |" for _, isi in tabel.iterrows()]
    st.markdown("\n".join(baris))
