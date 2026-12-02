# Fuzzy Logic Controller AC (Mamdani max-min + centroid), logika ditulis dari nol tanpa NumPy
# Y = Fan Speed, X1 = Temperature (C), X2 = Humidity (%)
# Jalankan: streamlit run app.py   (butuh: pip install streamlit matplotlib)
import streamlit as st
import matplotlib.pyplot as plt

# ---------- Palet warna ----------
ROSE = "#F9CBD6"   # rose quartz
BLUSH = "#F2AFBC"  # blush
WINE = "#9E182B"   # red wine
OAT = "#F2E0D2"    # oat milk (warna dasar)
DARK = "#5E0E1A"   # red wine versi lebih gelap, hanya untuk kontras garis grafik
LINES = [DARK, WINE, BLUSH]

plt.rcParams.update({
    "figure.facecolor": OAT, "axes.facecolor": OAT, "savefig.facecolor": OAT,
    "text.color": WINE, "axes.labelcolor": WINE, "axes.titlecolor": WINE,
    "axes.edgecolor": WINE, "xtick.color": WINE, "ytick.color": WINE,
    "axes.grid": True, "grid.color": BLUSH, "grid.alpha": 0.5, "grid.linewidth": 0.6,
})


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
    # 1) Fuzzification
    mu_t = {k: f(temp) for k, f in TEMP.items()}
    mu_h = {k: f(hum) for k, f in HUM.items()}
    # 2) Inference: AND = min, clip konsekuen, agregasi = max
    fired = []
    for (t, h), out in RULES.items():
        w = min(mu_t[t], mu_h[h])
        if w > 0:
            fired.append((t, h, out, w))
    clipped = [[min(FAN[out](v), w) for v in y] for _, _, out, w in fired]
    agg = [max(c[i] for c in clipped) for i in range(n)] if clipped else [0.0] * n
    # 3) Defuzzification: centroid
    area = trapezoid(agg, y)
    crisp = trapezoid([agg[i] * y[i] for i in range(n)], y) / area if area > 0 else 0.0
    return {"y": y, "mu_t": mu_t, "mu_h": mu_h, "fired": fired,
            "clipped": clipped, "agg": agg, "crisp": crisp}


# ---------- Grafik ----------
def curve(f, xs):
    return [f(v) for v in xs]


def mf_color(d, key):
    return LINES[list(d).index(key)]


def make_figure(temp, hum, r):
    xt, xh, y = linspace(0, 50, 501), linspace(0, 100, 1001), r["y"]
    fired, n = r["fired"], len(r["fired"])
    fig, ax = plt.subplots(n + 1, 3, figsize=(12, 2.4 * (n + 1)), squeeze=False)
    for i, (t, h, out, w) in enumerate(fired):
        for k, f in TEMP.items():
            ax[i][0].plot(xt, curve(f, xt), lw=2, color=mf_color(TEMP, k), alpha=1 if k == t else 0.3)
        ax[i][0].fill_between(xt, 0, [min(TEMP[t](v), r["mu_t"][t]) for v in xt],
                              color=mf_color(TEMP, t), alpha=0.35)
        ax[i][0].axvline(temp, color=WINE, ls="--")
        ax[i][0].set_title(f"{t} (mu={r['mu_t'][t]:.2f})", fontsize=9)
        for k, f in HUM.items():
            ax[i][1].plot(xh, curve(f, xh), lw=2, color=mf_color(HUM, k), alpha=1 if k == h else 0.3)
        ax[i][1].fill_between(xh, 0, [min(HUM[h](v), r["mu_h"][h]) for v in xh],
                              color=mf_color(HUM, h), alpha=0.35)
        ax[i][1].axvline(hum, color=WINE, ls="--")
        ax[i][1].set_title(f"{h} (mu={r['mu_h'][h]:.2f})", fontsize=9)
        for k, f in FAN.items():
            ax[i][2].plot(y, curve(f, y), lw=2, color=mf_color(FAN, k), alpha=1 if k == out else 0.3)
        ax[i][2].fill_between(y, 0, r["clipped"][i], color=WINE, alpha=0.45)
        ax[i][2].set_title(f"{out} (clip = min = {w:.2f})", fontsize=9)
        for a in ax[i]:
            a.set_ylim(0, 1.05)
    ax[n][0].axis("off")
    ax[n][1].axis("off")
    ax[n][2].plot(y, r["agg"], color=WINE, lw=2)
    ax[n][2].fill_between(y, 0, r["agg"], color=WINE, alpha=0.5)
    ax[n][2].axvline(r["crisp"], color=DARK, ls="--")
    ax[n][2].set_title(f"Agregasi (max) & centroid z* = {r['crisp']:.3f}", fontsize=9)
    ax[n][2].set_xlabel("Fan Speed")
    ax[n][2].set_ylim(0, 1.05)
    fig.tight_layout()
    return fig


def plot_mfs():
    fig, ax = plt.subplots(1, 3, figsize=(12, 2.8))
    for a, xs, d, title, xl in [(ax[0], linspace(0, 50, 501), TEMP, "IMF Temperature", "Temperature (°C)"),
                                (ax[1], linspace(0, 100, 1001), HUM, "IMF Humidity", "Humidity (%)"),
                                (ax[2], linspace(0, 3, 301), FAN, "OMF Fan Speed", "Fan Speed")]:
        for k, f in d.items():
            a.plot(xs, curve(f, xs), lw=2, color=mf_color(d, k), label=k)
        a.set_title(title, fontsize=10)
        a.set_xlabel(xl)
        a.set_ylim(0, 1.05)
        a.legend(fontsize=8, facecolor=OAT, edgecolor=BLUSH)
    fig.tight_layout()
    return fig


# ====================== UI ======================
st.set_page_config(page_title="Fuzzy AC Fan Speed", layout="wide")

st.markdown(
    f'<style>\n'
    f'.stApp, [data-testid="stHeader"] {{ background: {OAT}; }}\n'
    f'.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,\n'
    f'[data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] {{ color: {WINE}; }}\n'
    f'[data-testid="stSidebar"] {{ background: {ROSE}; }}\n'
    f'[data-testid="stMetric"] {{ background: {ROSE}; border: 1px solid {BLUSH}; border-radius: 28px; padding: 14px 22px; }}\n'
    f'[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{ color: {WINE}; }}\n'
    f'div[data-baseweb="input"], div[data-baseweb="base-input"] {{ background: {OAT}; border-radius: 999px; }}\n'
    f'div[data-baseweb="input"] {{ border: 1px solid {WINE}; }}\n'
    f'div[data-baseweb="input"] input {{ color: {WINE}; background: transparent; }}\n'
    f'[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {{ background: {BLUSH}; color: {WINE}; }}\n'
    f'button[data-baseweb="tab"] {{ color: {WINE}; border-radius: 999px; padding: 6px 18px; }}\n'
    f'button[data-baseweb="tab"][aria-selected="true"] {{ background: {BLUSH}; font-weight: 600; }}\n'
    f'div[data-baseweb="tab-highlight"] {{ background: {WINE}; }}\n'
    f'div[data-baseweb="tab-border"] {{ background: {BLUSH}; }}\n'
    f'table.ft {{ width: 100%; border-collapse: separate; border-spacing: 0; border: 1px solid {WINE}; border-radius: 16px; overflow: hidden; margin-bottom: 12px; }}\n'
    f'table.ft th {{ background: {WINE}; color: {OAT}; padding: 8px 12px; text-align: left; }}\n'
    f'table.ft td {{ background: {ROSE}; color: {WINE}; padding: 8px 12px; border-top: 1px solid {BLUSH}; }}\n'
    f'table.ft tr:nth-child(even) td {{ background: {OAT}; }}\n'
    f'</style>\n',
    unsafe_allow_html=True)


def html_table(rows):
    cols = list(rows[0].keys())
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{r[c]}</td>" for c in cols) + "</tr>" for r in rows)
    st.markdown(f'<table class="ft"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
                unsafe_allow_html=True)


st.title("Fuzzy Logic Controller: Fan Speed AC")
st.caption("Mamdani max–min inference • defuzzifikasi centroid • Fundamentals of Intelligent Systems")

with st.sidebar:
    st.header("Input")
    temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=32.9, step=0.1, format="%.1f")
    hum = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=64.0, step=1.0, format="%.1f")

res = infer(temp, hum)

c1, c2, c3 = st.columns(3)
c1.metric("Temperature", f"{temp:.1f} °C")
c2.metric("Humidity", f"{hum:.1f} %")
c3.metric("Fan Speed (z*)", f"{res['crisp']:.4f}")

tab1, tab2, tab3 = st.tabs(["Grafik inferensi", "Fuzzification → Inference → Defuzzification", "Knowledge Base"])

with tab1:
    if res["fired"]:
        st.pyplot(make_figure(temp, hum, res))
    else:
        st.warning("Tidak ada rule yang aktif untuk input ini.")

with tab2:
    st.subheader("1. Fuzzification (crisp → fuzzy)")
    a, b = st.columns(2)
    with a:
        html_table([{"Temperature": k, "mu": f"{v:.4f}"} for k, v in res["mu_t"].items()])
    with b:
        html_table([{"Humidity": k, "mu": f"{v:.4f}"} for k, v in res["mu_h"].items()])
    st.subheader("2. Inference (Mamdani: min pada AND, clip, lalu max)")
    if res["fired"]:
        html_table([{"Rule": f"IF {t} AND {h} THEN {o}", "min(mu_T, mu_H)": f"{w:.4f}"}
                    for t, h, o, w in res["fired"]])
    st.latex(r"\mu_{B^k}(y)=\max_k\left[\min\left(\mu_{A_1^k}(input(i)),\mu_{A_2^k}(input(j))\right)\right]")
    st.subheader("3. Defuzzification (centroid)")
    st.latex(r"z^* = \frac{\int \mu_C(z)\cdot z\,dz}{\int \mu_C(z)\,dz} = " + f"{res['crisp']:.4f}")

with tab3:
    st.subheader("Fuzzy rule sets")
    html_table([{"Temp \\ Hum": t, **{h: RULES[(t, h)] for h in HUM}} for t in TEMP])
    st.subheader("Membership functions")
    st.pyplot(plot_mfs())
