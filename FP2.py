"""
Fuzzy C-Means (FCM) Clustering - UCI Heart Disease (Cleveland)
EB234603 Fundamental of Intelligent System

Jalankan:  streamlit run app.py
File 'processed.cleveland.data' harus satu folder dengan app.py
"""
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed.cleveland.data")
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
# ---- Palet warna UI (hanya untuk tampilan web; grafik matplotlib tetap standar) ----
CHALK = "#E3D6BF"      # warna dasar (background halaman)
AMARANTH = "#933B5B"   # aksen utama: judul, tombol utama, slider, tab aktif
THULIAN = "#B5728A"    # aksen kedua: border kartu, tombol download, hover
BROOK = "#AABAAE"      # sidebar, kotak hasil
OLIVE = "#9F9679"      # garis, header tabel, border input
INK = "#3B1B28"        # turunan Amaranth yang gelap, khusus teks
PAPER = "#F3ECDD"      # turunan Chalk yang terang, khusus latar kartu / input
PLOT_COLORS = ["red", "orange", "green", "blue", "purple", "brown", "pink", "gray"]


# ----------------------------------------------------------------------
# FCM (struktur sama dengan kode dosen: FCM Code 1 & 2)
# ----------------------------------------------------------------------
class FCM:
    def __init__(self, dat, c=3, weight=2, tolerance=0.01, max_iter=300, seed=0):
        self.dat = np.array(dat, dtype=float)
        self.n_dat = len(self.dat)
        self.c = c                  # number of cluster
        self.weight = weight        # fuzzy weight (m')
        self.tolerance = tolerance  # error tolerance each iteration
        self.max_iter = max_iter
        self.rng = np.random.RandomState(seed)

    def power(self, dat):
        out = []
        for i in range(len(dat)):
            out.append([j ** self.weight for j in dat[i]])
        return np.array(out)

    def init_u(self):
        self.u = np.zeros((self.c, self.n_dat))
        for i in range(self.n_dat):
            temp = self.rng.randint(0, self.c)  # randomize the u matrix
            self.u[temp, i] = 0.999             # value is not 1 to avoid zero division

    def calc_center(self):
        # calculate the center vector (v)
        num = np.matmul(self.power(self.u), self.dat)
        den = [[0 for i in range(1)] for j in range(len(self.u))]
        for i in range(len(self.u)):
            for j in range(len(self.u[0])):
                den[i][0] += (self.u[i][j]) ** self.weight
        self.v = np.divide(num, den)

    def calc_distance(self):
        # calculate the distance (d) between each data and center vector
        self.d = [[0 for i in range(len(self.dat))] for j in range(len(self.v))]
        for i in range(len(self.v)):
            for k in range(len(self.dat)):
                temp = 0
                for j in range(len(self.dat[0])):
                    temp += (self.dat[k][j] - self.v[i][j]) ** 2
                self.d[i][k] = np.sqrt(temp)

    def update_u(self):
        # update the u value
        self.u_last = self.u
        self.u = np.zeros((self.c, self.n_dat))
        for i in range(len(self.v)):
            for k in range(len(self.dat)):
                temp = 0
                for j in range(len(self.v)):
                    temp += (self.d[i][k] / self.d[j][k]) ** (2 / (self.weight - 1))
                if math.isnan(temp ** -1):  # division with 0 can occurred if center = data
                    self.u[i][k] = 1
                else:
                    self.u[i][k] = temp ** -1

    def run(self):
        self.init_u()
        self.history = []
        self.n_iter = 0
        with np.errstate(divide="ignore", invalid="ignore"):
            for it in range(1, self.max_iter + 1):
                self.calc_center()
                self.calc_distance()
                self.update_u()
                # fungsi objektif J = sum(u^m * d^2)
                self.history.append(float(np.sum(self.power(self.u) * np.array(self.d) ** 2)))
                self.n_iter = it
                if np.linalg.norm(self.u - self.u_last) <= self.tolerance:
                    break
        self.labels = np.argmax(self.u, axis=0)
        self.pc = float(np.sum(self.u ** 2) / self.n_dat)  # partition coefficient
        return self

    def membership(self, x):
        # derajat keanggotaan untuk 1 data baru terhadap pusat cluster yang sudah jadi
        d = [max(np.sqrt(np.sum((np.array(x) - self.v[i]) ** 2)), 1e-10) for i in range(self.c)]
        mu = []
        for i in range(self.c):
            temp = 0
            for j in range(self.c):
                temp += (d[i] / d[j]) ** (2 / (self.weight - 1))
            mu.append(temp ** -1)
        return mu


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def parse_data(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append([float("nan") if v.strip() == "?" else float(v) for v in line.split(",")])
    return np.array(rows)


def to_csv(header, rows):
    lines = [",".join(header)]
    for r in rows:
        lines.append(",".join(str(v) for v in r))
    return "\n".join(lines)


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.set_page_config(page_title="Fuzzy C-Means - Heart Disease", layout="wide")
st.markdown(f"""<style>
:root {{ color-scheme: light; }}
/* halaman & sidebar */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{ background: {CHALK} !important; }}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {{ background: {BROOK} !important; }}
[data-testid="stSidebar"] {{ border-right: 3px solid {AMARANTH}; }}
hr {{ border-color: {OLIVE} !important; }}
/* teks */
.stApp, .stApp p, .stApp label, .stApp li, .stApp span, .stApp small,
[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p {{ color: {INK}; }}
h1, h1 span, h2, h2 span, h3, h3 span {{ color: {AMARANTH} !important; }}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h2 span,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h3 span {{ color: {INK} !important; }}
/* kartu metrik */
[data-testid="stMetric"] {{ background: {PAPER}; border: 2px solid {THULIAN}; border-radius: 10px;
                            padding: .6rem 1rem; }}
[data-testid="stMetricLabel"] p {{ color: {INK} !important; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{ color: {AMARANTH} !important; }}
/* tab */
[role="tablist"] {{ border-bottom: 1px solid {OLIVE}; }}
[data-testid="stTab"] p {{ color: {INK} !important; }}
[data-testid="stTab"][aria-selected="true"] p {{ color: {AMARANTH} !important; font-weight: 700; }}
.react-aria-SelectionIndicator {{ background: {AMARANTH} !important; }}
/* tombol */
button[data-testid="stBaseButton-primary"] {{ background: {AMARANTH} !important; border-color: {AMARANTH} !important; }}
button[data-testid="stBaseButton-primary"] p {{ color: #FFFFFF !important; }}
button[data-testid="stBaseButton-primary"]:hover {{ background: {THULIAN} !important; border-color: {THULIAN} !important; }}
[data-testid="stDownloadButton"] button {{ background: {THULIAN} !important; border-color: {AMARANTH} !important; }}
[data-testid="stDownloadButton"] button p {{ color: {INK} !important; font-weight: 700; }}
[data-testid="stFileUploaderDropzone"] button, [data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{ background: {PAPER} !important; border-color: {OLIVE} !important; color: {INK} !important; }}
/* input */
[data-baseweb="select"] div, [data-baseweb="input"], [data-baseweb="input"] > div, [data-baseweb="base-input"],
[data-testid="stFileUploaderDropzone"], input {{ background: {PAPER} !important; color: {INK} !important; }}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-testid="stFileUploaderDropzone"] {{
    border: 1px solid {OLIVE} !important; border-radius: 8px; }}
[data-testid="stSelectbox"] div, [data-testid="stSelectbox"] [role="button"] {{ background: {PAPER} !important; }}
[data-testid="stSelectbox"] [data-testid="stWidgetLabel"], [data-testid="stSelectbox"] [data-testid="stWidgetLabel"] * {{ background: transparent !important; }}
[data-testid="stSelectbox"] svg, [data-testid="stNumberInput"] svg {{ fill: {INK} !important; color: {INK} !important; }}
[data-testid="stNumberInput"] * {{ border-color: {OLIVE} !important; }}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li {{ background: {PAPER} !important; color: {INK} !important; }}
/* slider: warna asli Streamlit digeser ke Amaranth */
[data-testid="stSlider"] [role="group"] > div > div {{ filter: hue-rotate(-18deg) saturate(.7) brightness(.9); }}
[data-testid="stSlider"] [role="slider"] {{ background: {AMARANTH} !important; }}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{ color: {AMARANTH} !important; }}
/* tabel */
[data-testid="stTable"] table {{ background: {PAPER}; border-collapse: collapse; }}
[data-testid="stTable"] th {{ background: {OLIVE} !important; color: {INK} !important; border: 1px solid {OLIVE} !important; }}
[data-testid="stTable"] td {{ color: {INK} !important; border: 1px solid {BROOK} !important; }}
[data-testid="stTable"], [data-testid="stTable"] table {{ border-color: {OLIVE} !important; }}
[data-testid="stTabs"] *:not(.react-aria-SelectionIndicator) {{ border-color: {OLIVE} !important; }}
/* kotak info / peringatan */
[data-testid="stAlert"] {{ background: {PAPER} !important; border: 1px solid {OLIVE}; border-left: 6px solid {THULIAN}; }}
[data-testid="stAlert"] p, [data-testid="stAlert"] div {{ color: {INK} !important; }}
/* kotak hasil uji data baru */
.result-box {{ background: {BROOK}; border-left: 6px solid {AMARANTH}; padding: .7rem 1rem;
              border-radius: 6px; color: {INK}; }}
</style>""", unsafe_allow_html=True)
st.title("Fuzzy C-Means Clustering")
st.caption("Dataset: UCI Heart Disease (Cleveland) | EB234603 Fundamental of Intelligent System")

raw = None
with st.sidebar:
    st.header("Dataset")
    up = st.file_uploader("Upload file lain (opsional, format sama)", type=["data", "csv", "txt"])
    if up is not None:
        raw = parse_data(up.getvalue().decode("utf-8"))
    elif os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f:
            raw = parse_data(f.read())

if raw is None:
    st.error("File 'processed.cleveland.data' tidak ditemukan. Taruh satu folder dengan app.py "
             "atau upload lewat sidebar.")
    st.stop()

cols = COLS if raw.shape[1] == len(COLS) else [f"col{i}" for i in range(raw.shape[1])]
default_x = cols.index("thalach") if "thalach" in cols else 0
default_y = cols.index("oldpeak") if "oldpeak" in cols else 1

with st.sidebar:
    st.header("Fitur")
    fx = st.selectbox("Fitur X", cols, index=default_x)
    fy = st.selectbox("Fitur Y", cols, index=default_y)

    st.header("Parameter FCM")
    c = st.slider("Jumlah cluster (c)", 2, 8, 3)
    weight = st.slider("Fuzzy weight (m')", 1.1, 5.0, 2.0, 0.1)
    tolerance = st.select_slider("Toleransi", options=[1e-1, 1e-2, 1e-3, 1e-4, 1e-5], value=1e-2,
                                 format_func=lambda v: f"{v:g}")
    max_iter = st.number_input("Maks. iterasi", 10, 1000, 300, 10)
    seed = st.number_input("Random seed", 0, 9999, 0, 1)
    run = st.button("Jalankan FCM", type="primary", width="stretch")

if fx == fy:
    st.warning("Pilih dua fitur yang berbeda.")
    st.stop()

ix, iy = cols.index(fx), cols.index(fy)
sub = raw[:, [ix, iy]]
dat = sub[~np.isnan(sub).any(axis=1)]  # buang baris yang ada nilai '?'

tab_data, tab_fcm = st.tabs(["Data", "Hasil FCM"])

with tab_data:
    st.write(f"Jumlah data: **{len(dat)}** | Fitur: **{fx}**, **{fy}**")
    st.table([{"Fitur": name, "Min": dat[:, k].min(), "Maks": dat[:, k].max(),
               "Rata-rata": round(float(dat[:, k].mean()), 3),
               "Std": round(float(dat[:, k].std()), 3)}
              for k, name in enumerate([fx, fy])])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(dat[:, 0], dat[:, 1])
    ax.set_title("Data")
    ax.set_xlabel(fx)
    ax.set_ylabel(fy)
    ax.grid(True)
    st.pyplot(fig)

with tab_fcm:
    if run:
        with st.spinner("Menghitung FCM..."):
            model = FCM(dat, c=c, weight=weight, tolerance=tolerance,
                        max_iter=int(max_iter), seed=int(seed)).run()
        st.session_state["model"] = model
        st.session_state["ctx"] = (fx, fy, dat)

    if "model" not in st.session_state:
        st.info("Atur parameter di sidebar lalu klik **Jalankan FCM**.")
    else:
        model = st.session_state["model"]
        fx_, fy_, X = st.session_state["ctx"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Iterasi", model.n_iter)
        m2.metric("Objective J", f"{model.history[-1]:.2f}")
        m3.metric("Partition Coefficient", f"{model.pc:.4f}")

        col_a, col_b = st.columns(2)
        with col_a:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            ax.scatter(X[:, 0], X[:, 1])
            ax.set_title("Data")
            ax.set_xlabel(fx_)
            ax.set_ylabel(fy_)
            ax.grid(True)
            st.pyplot(fig)
        with col_b:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            for k in range(model.c):
                pts = X[model.labels == k]
                ax.scatter(pts[:, 0], pts[:, 1], color=PLOT_COLORS[k % len(PLOT_COLORS)], label=f"Cluster {k}")
                ax.scatter(model.v[k][0], model.v[k][1], marker="x", s=120, linewidths=3,
                           color=PLOT_COLORS[k % len(PLOT_COLORS)])
            ax.set_title("FCM Clustering")
            ax.set_xlabel(fx_)
            ax.set_ylabel(fy_)
            ax.grid(True)
            ax.legend()
            st.pyplot(fig)

        st.subheader("Pusat cluster")
        counts = np.bincount(model.labels, minlength=model.c)
        st.table([{"Cluster": k, fx_: round(float(model.v[k][0]), 3),
                   fy_: round(float(model.v[k][1]), 3), "Jumlah data": int(counts[k])}
                  for k in range(model.c)])

        st.subheader("Konvergensi fungsi objektif")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(range(1, len(model.history) + 1), model.history, marker="o", markersize=3)
        ax.set_xlabel("Iterasi")
        ax.set_ylabel("J")
        ax.grid(True)
        st.pyplot(fig)

        st.subheader("Derajat keanggotaan (membership)")
        rows = []
        for k in range(len(X)):
            row = {fx_: X[k][0], fy_: X[k][1]}
            for i in range(model.c):
                row[f"u_cluster{i}"] = round(float(model.u[i][k]), 4)
            row["cluster"] = int(model.labels[k])
            rows.append(row)
        with st.container(height=320):
            st.table(rows)
        header = list(rows[0].keys())
        st.download_button("Download hasil (CSV)",
                           to_csv(header, [list(r.values()) for r in rows]),
                           "hasil_fcm.csv", "text/csv")

        st.subheader("Uji data baru")
        t1, t2 = st.columns(2)
        vx = t1.number_input(fx_, value=float(round(X[:, 0].mean(), 2)))
        vy = t2.number_input(fy_, value=float(round(X[:, 1].mean(), 2)))
        mu = model.membership([vx, vy])
        st.table([{f"Cluster {i}": round(float(mu[i]), 4) for i in range(model.c)}])
        st.markdown(f'<div class="result-box">Data masuk ke <b>Cluster {int(np.argmax(mu))}</b> '
                    f'(membership {max(mu):.3f})</div>', unsafe_allow_html=True)
