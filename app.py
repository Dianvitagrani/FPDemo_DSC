# Fuzzy Logic Controller AC (Mamdani max-min + centroid), logika ditulis dari nol tanpa NumPy
# Y = Fan Speed, X1 = Temperature (C), X2 = Humidity (%)
# Jalankan: streamlit run app.py   (butuh: pip install streamlit matplotlib)
import streamlit as st
import matplotlib.pyplot as plt


# ---------- Utilitas dasar ----------
def interp(x, xp, fp):
    # interpolasi linear sebagian, xp harus terurut naik
    if x <= xp[0]:
        return fp[0]
    if x >= xp[-1]:
        return fp[-1]
    for i in range(len(xp) - 1):
        if xp[i] <= x <= xp[i + 1]:
            return fp[i] + (fp[i + 1] - fp[i]) * (x - xp[i]) / (xp[i + 1] - xp[i])


def linspace(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def trapezoid(ys, xs):
    # integral numerik metode trapesium
    return sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2 for i in range(len(xs) - 1))


class MF:
    def __init__(self, xp, fp):
        self.xp, self.fp = xp, fp

    def __call__(self, x):
        return interp(x, self.xp, self.fp)


# ---------- Membership function (Figure 1 & 2) ----------
TEMP = {
    "T_Low":  MF([0, 10, 20, 50], [1, 1, 0, 0]),
    "T_Med":  MF([0, 15, 25, 35, 50], [0, 0, 1, 0, 0]),
    "T_High": MF([0, 30, 40, 50], [0, 0, 1, 1]),
}
HUM = {
    "H_Low":  MF([0, 20, 40, 100], [1, 1, 0, 0]),
    "H_Med":  MF([0, 30, 50, 70, 100], [0, 0, 1, 0, 0]),
    "H_High": MF([0, 60, 80, 100], [0, 0, 1, 1]),
}
FAN = {
    "FS_Slow": MF([0, 1.0, 1.5, 3], [1, 1, 0, 0]),
    "FS_Med":  MF([0, 1.0, 1.5, 2.0, 3], [0, 0, 1, 0, 0]),
    "FS_Fast": MF([0, 1.5, 2.0, 3], [0, 0, 1, 1]),
}

# ---------- Rule base (Figure 3) ----------
RULES = {
    ("T_Low", "H_Low"): "FS_Slow",  ("T_Low", "H_Med"): "FS_Slow",  ("T_Low", "H_High"): "FS_Med",
    ("T_Med", "H_Low"): "FS_Slow",  ("T_Med", "H_Med"): "FS_Med",   ("T_Med", "H_High"): "FS_Fast",
    ("T_High", "H_Low"): "FS_Med",  ("T_High", "H_Med"): "FS_Fast", ("T_High", "H_High"): "FS_Fast",
}


# ---------- Inferensi Mamdani ----------
def infer(temp, hum, n=3001):
    y = linspace(0, 3, n)
    # 1) Fuzzifikasi
    mu_t = {k: f(temp) for k, f in TEMP.items()}
    mu_h = {k: f(hum) for k, f in HUM.items()}
    # 2) Evaluasi rule (AND = min)
    fired = []
    for (t, h), out in RULES.items():
        w = min(mu_t[t], mu_h[h])
        if w > 0:
            fired.append((t, h, out, w))
    # 3) Implikasi (clip) dan agregasi (max)
    clipped = [[min(FAN[out](v), w) for v in y] for _, _, out, w in fired]
    agg = [max(c[i] for c in clipped) for i in range(n)] if clipped else [0.0] * n
    # 4) Defuzzifikasi centroid
    area = trapezoid(agg, y)
    crisp = trapezoid([agg[i] * y[i] for i in range(n)], y) / area if area > 0 else 0.0
    return {"y": y, "mu_t": mu_t, "mu_h": mu_h, "fired": fired,
            "clipped": clipped, "agg": agg, "crisp": crisp}


PALETTE = {
    "rose_quartz": "#F9CBD6",
    "blush": "#F2AFBC",
    "red_wine": "#9E182B",
    "oat_milk": "#F2E0D2",
    "cream_light": "#FAF2EC",
    "ink_dark": "#4A151E",
}


def style_axis(ax):
    ax.set_facecolor(PALETTE["cream_light"])
    ax.tick_params(colors=PALETTE["ink_dark"], labelsize=8)
    ax.xaxis.label.set_color(PALETTE["ink_dark"])
    ax.yaxis.label.set_color(PALETTE["ink_dark"])
    ax.title.set_color(PALETTE["red_wine"])
    ax.grid(True, linestyle=":", linewidth=0.6, color=PALETTE["blush"], alpha=0.8)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["blush"])
        spine.set_linewidth(1.0)


def curve(f, xs):
    return [f(v) for v in xs]


def make_figure(temp, hum, r):
    xt, xh, y = linspace(0, 50, 501), linspace(0, 100, 1001), r["y"]
    fired, n = r["fired"], len(r["fired"])
    fig, ax = plt.subplots(n + 1, 3, figsize=(12, 2.5 * (n + 1)), squeeze=False)
    fig.patch.set_facecolor(PALETTE["oat_milk"])

    curve_colors = [PALETTE["blush"], "#C96A7B", PALETTE["red_wine"]]

    for i, (t, h, out, w) in enumerate(fired):
        for idx, (k, f) in enumerate(TEMP.items()):
            active = k == t
            ax[i][0].plot(
                xt, curve(f, xt),
                color=PALETTE["red_wine"] if active else curve_colors[idx % 3],
                lw=1.8 if active else 1.0,
                alpha=1.0 if active else 0.45
            )
        ax[i][0].fill_between(
            xt, 0, [min(TEMP[t](v), r["mu_t"][t]) for v in xt],
            color=PALETTE["blush"], alpha=0.55
        )
        ax[i][0].axvline(temp, color=PALETTE["red_wine"], ls="--", lw=1.2)
        ax[i][0].set_title(f"{t} (mu={r['mu_t'][t]:.2f})", fontsize=9, fontweight="bold")

        for idx, (k, f) in enumerate(HUM.items()):
            active = k == h
            ax[i][1].plot(
                xh, curve(f, xh),
                color=PALETTE["red_wine"] if active else curve_colors[idx % 3],
                lw=1.8 if active else 1.0,
                alpha=1.0 if active else 0.45
            )
        ax[i][1].fill_between(
            xh, 0, [min(HUM[h](v), r["mu_h"][h]) for v in xh],
            color=PALETTE["blush"], alpha=0.55
        )
        ax[i][1].axvline(hum, color=PALETTE["red_wine"], ls="--", lw=1.2)
        ax[i][1].set_title(f"{h} (mu={r['mu_h'][h]:.2f})", fontsize=9, fontweight="bold")

        for idx, (k, f) in enumerate(FAN.items()):
            active = k == out
            ax[i][2].plot(
                y, curve(f, y),
                color=PALETTE["red_wine"] if active else curve_colors[idx % 3],
                lw=1.8 if active else 1.0,
                alpha=1.0 if active else 0.45
            )
        ax[i][2].fill_between(y, 0, r["clipped"][i], color=PALETTE["red_wine"], alpha=0.35)
        ax[i][2].set_title(f"{out} (clip = min = {w:.2f})", fontsize=9, fontweight="bold")

        for a in ax[i]:
            a.set_ylim(0, 1.05)
            style_axis(a)

    ax[n][0].axis("off")
    ax[n][1].axis("off")
    ax[n][2].plot(y, r["agg"], color=PALETTE["red_wine"], lw=2.0)
    ax[n][2].fill_between(y, 0, r["agg"], color=PALETTE["blush"], alpha=0.65)
    ax[n][2].axvline(r["crisp"], color=PALETTE["red_wine"], ls="--", lw=1.5)
    ax[n][2].set_title(f"Agregasi (max) & centroid = {r['crisp']:.3f}", fontsize=9, fontweight="bold")
    ax[n][2].set_xlabel("Fan Speed")
    ax[n][2].set_ylim(0, 1.05)
    style_axis(ax[n][2])

    fig.tight_layout()
    return fig


def plot_mfs():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.0))
    fig.patch.set_facecolor(PALETTE["oat_milk"])
    line_palette = ["#D97B8D", PALETTE["red_wine"], "#7A1020"]

    for a, xs, d, title, xl in [
        (ax[0], linspace(0, 50, 501), TEMP, "IMF Temperature", "Temperature (°C)"),
        (ax[1], linspace(0, 100, 1001), HUM, "IMF Humidity", "Humidity (%)"),
        (ax[2], linspace(0, 3, 301), FAN, "OMF Fan Speed", "Fan Speed"),
    ]:
        for idx, (k, f) in enumerate(d.items()):
            a.plot(xs, curve(f, xs), label=k, color=line_palette[idx % 3], lw=2.0)
        a.set_title(title, fontsize=10, fontweight="bold")
        a.set_xlabel(xl)
        a.set_ylim(0, 1.05)
        style_axis(a)
        leg = a.legend(fontsize=8, facecolor=PALETTE["rose_quartz"], edgecolor=PALETTE["blush"])
        for text in leg.get_texts():
            text.set_color(PALETTE["ink_dark"])

    fig.tight_layout()
    return fig


st.set_page_config(page_title="Fuzzy AC Fan Speed", layout="wide")

st.markdown(f"""
<style>
    .stApp {{
        background-color: {PALETTE["oat_milk"]};
        color: {PALETTE["ink_dark"]};
    }}

    header[data-testid="stHeader"] {{
        background-color: {PALETTE["oat_milk"]};
    }}

    section[data-testid="stSidebar"] {{
        background-color: {PALETTE["rose_quartz"]};
        border-right: 2px solid {PALETTE["blush"]};
    }}
    section[data-testid="stSidebar"] * {{
        color: {PALETTE["ink_dark"]};
    }}

    h1, h2, h3 {{
        color: {PALETTE["red_wine"]} !important;
        font-weight: 700 !important;
    }}
    .stCaption, [data-testid="stCaptionContainer"] {{
        color: #7A2E3A !important;
    }}

    div[data-testid="stNumberInput"] input {{
        background-color: {PALETTE["cream_light"]} !important;
        color: {PALETTE["red_wine"]} !important;
        border: 1.5px solid {PALETTE["blush"]} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }}
    div[data-testid="stNumberInput"] button {{
        background-color: {PALETTE["blush"]} !important;
        color: {PALETTE["red_wine"]} !important;
        border: none !important;
    }}
    div[data-testid="stNumberInput"] button:hover {{
        background-color: {PALETTE["red_wine"]} !important;
        color: {PALETTE["cream_light"]} !important;
    }}

    div[data-testid="stMetric"] {{
        background-color: {PALETTE["rose_quartz"]};
        border: 1.5px solid {PALETTE["blush"]};
        border-left: 6px solid {PALETTE["red_wine"]};
        padding: 16px 20px;
        border-radius: 16px;
        box-shadow: 0 4px 12px rgba(158, 24, 43, 0.08);
    }}
    div[data-testid="stMetricLabel"] p {{
        color: {PALETTE["ink_dark"]} !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }}
    div[data-testid="stMetricValue"] {{
        color: {PALETTE["red_wine"]} !important;
        font-weight: 800 !important;
    }}

    button[data-baseweb="tab"] {{
        background-color: {PALETTE["rose_quartz"]} !important;
        color: {PALETTE["ink_dark"]} !important;
        border-radius: 12px 12px 0 0 !important;
        border: 1px solid {PALETTE["blush"]} !important;
        margin-right: 6px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background-color: {PALETTE["red_wine"]} !important;
        color: {PALETTE["oat_milk"]} !important;
        border-color: {PALETTE["red_wine"]} !important;
    }}
    div[data-baseweb="tab-highlight"] {{
        background-color: {PALETTE["red_wine"]} !important;
    }}

    div[data-testid="stDataFrame"] {{
        background-color: {PALETTE["cream_light"]};
        border: 1.5px solid {PALETTE["blush"]};
        border-radius: 12px;
        padding: 4px;
    }}

    div[data-testid="stMarkdownContainer"] .katex-display {{
        background-color: {PALETTE["rose_quartz"]};
        border: 1.5px solid {PALETTE["blush"]};
        border-radius: 14px;
        padding: 16px;
        color: {PALETTE["red_wine"]};
    }}
</style>
""", unsafe_allow_html=True)

st.title("Fuzzy Logic Controller: Fan Speed AC")
st.caption("Mamdani max–min inference • defuzzifikasi centroid • EB4504 Fundamentals of Intelligent Systems")

with st.sidebar:
    st.header("Input Parameter")
    temp = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        value=32.9,
        step=0.1,
        format="%.1f",
    )
    hum = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=64.0,
        step=1.0,
        format="%.1f",
    )
    st.markdown("---")
    st.markdown("**Rule Base**")
    st.dataframe(
        [{"Temp \\ Hum": t, **{h: RULES[(t, h)] for h in HUM}} for t in TEMP],
        hide_index=True,
        use_container_width=True,
    )

res = infer(temp, hum)

c1, c2, c3 = st.columns(3)
c1.metric("Temperature", f"{temp:.1f} °C")
c2.metric("Humidity", f"{hum:.1f} %")
c3.metric("Fan Speed (Centroid)", f"{res['crisp']:.4f}")

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Proses inferensi", "Langkah perhitungan", "Membership function"])

with tab1:
    if res["fired"]:
        st.pyplot(make_figure(temp, hum, res))
    else:
        st.warning("Tidak ada rule yang aktif untuk input ini.")

with tab2:
    st.subheader("1. Fuzzifikasi")
    a, b = st.columns(2)
    a.dataframe([{"Set": k, "mu": round(v, 4)} for k, v in res["mu_t"].items()], hide_index=True, use_container_width=True)
    b.dataframe([{"Set": k, "mu": round(v, 4)} for k, v in res["mu_h"].items()], hide_index=True, use_container_width=True)
    st.subheader("2. Rule aktif (AND = min)")
    if res["fired"]:
        st.dataframe(
            [{"Rule": f"IF {t} AND {h} THEN {o}", "min(mu_T, mu_H)": round(w, 4)} for t, h, o, w in res["fired"]],
            hide_index=True,
            use_container_width=True,
        )
    st.subheader("3. Agregasi (max) dan defuzzifikasi centroid")
    st.latex(r"y^* = \frac{\int y\,\mu(y)\,dy}{\int \mu(y)\,dy} = " + f"{res['crisp']:.4f}")

with tab3:
    st.pyplot(plot_mfs())
