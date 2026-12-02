"""
Fuzzy Logic Controller AC (Mamdani, max-min, centroid) - Streamlit GUI
Y  = Fan Speed, X1 = Temperature (C), X2 = Humidity (%)
Jalankan: streamlit run app.py
"""
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

trapz = getattr(np, "trapezoid", None) or np.trapz  # kompatibel NumPy 1.x & 2.x


# ---------- Membership functions (dari Figure 1 & 2) ----------
class MF:
    def __init__(self, xp, fp):
        self.xp, self.fp = xp, fp

    def __call__(self, x):
        return np.interp(x, self.xp, self.fp)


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


def infer(temp, hum):
    y = np.linspace(0, 3, 3001)
    mu_t = {k: float(f(temp)) for k, f in TEMP.items()}
    mu_h = {k: float(f(hum)) for k, f in HUM.items()}
    fired = [(t, h, out, min(mu_t[t], mu_h[h]))
             for (t, h), out in RULES.items() if min(mu_t[t], mu_h[h]) > 0]
    clipped = [np.minimum(FAN[out](y), w) for _, _, out, w in fired]
    agg = np.max(clipped, axis=0) if clipped else np.zeros_like(y)
    area = trapz(agg, y)
    crisp = trapz(agg * y, y) / area if area > 0 else 0.0
    return dict(y=y, mu_t=mu_t, mu_h=mu_h, fired=fired, clipped=clipped, agg=agg, crisp=crisp)


def make_figure(temp, hum, r):
    xt, xh, y = np.linspace(0, 50, 501), np.linspace(0, 100, 1001), r["y"]
    fired, n = r["fired"], len(r["fired"])
    fig, ax = plt.subplots(n + 1, 3, figsize=(12, 2.4 * (n + 1)), squeeze=False)
    for i, (t, h, out, w) in enumerate(fired):
        for k, f in TEMP.items():
            ax[i, 0].plot(xt, f(xt), lw=1, alpha=1 if k == t else 0.35)
        ax[i, 0].fill_between(xt, 0, np.minimum(TEMP[t](xt), r["mu_t"][t]), alpha=0.3)
        ax[i, 0].axvline(temp, color="k", ls="--")
        ax[i, 0].set_title(f"{t} (mu={r['mu_t'][t]:.2f})", fontsize=9)
        for k, f in HUM.items():
            ax[i, 1].plot(xh, f(xh), lw=1, alpha=1 if k == h else 0.35)
        ax[i, 1].fill_between(xh, 0, np.minimum(HUM[h](xh), r["mu_h"][h]), alpha=0.3)
        ax[i, 1].axvline(hum, color="k", ls="--")
        ax[i, 1].set_title(f"{h} (mu={r['mu_h'][h]:.2f})", fontsize=9)
        for k, f in FAN.items():
            ax[i, 2].plot(y, f(y), lw=1, alpha=1 if k == out else 0.35)
        ax[i, 2].fill_between(y, 0, r["clipped"][i], color="tab:red", alpha=0.4)
        ax[i, 2].set_title(f"{out} (clip = min = {w:.2f})", fontsize=9)
        for a in ax[i]:
            a.set_ylim(0, 1.05)
    ax[n, 0].axis("off")
    ax[n, 1].axis("off")
    ax[n, 2].plot(y, r["agg"], color="tab:red")
    ax[n, 2].fill_between(y, 0, r["agg"], color="tab:red", alpha=0.4)
    ax[n, 2].axvline(r["crisp"], color="k", ls="--")
    ax[n, 2].set_title(f"Agregasi (max) & centroid = {r['crisp']:.3f}", fontsize=9)
    ax[n, 2].set_xlabel("Fan Speed")
    ax[n, 2].set_ylim(0, 1.05)
    fig.tight_layout()
    return fig


def plot_mfs():
    xt, xh, y = np.linspace(0, 50, 501), np.linspace(0, 100, 1001), np.linspace(0, 3, 301)
    fig, ax = plt.subplots(1, 3, figsize=(12, 2.8))
    for a, x, d, title, xl in [(ax[0], xt, TEMP, "IMF Temperature", "Temperature (°C)"),
                               (ax[1], xh, HUM, "IMF Humidity", "Humidity (%)"),
                               (ax[2], y, FAN, "OMF Fan Speed", "Fan Speed")]:
        for k, f in d.items():
            a.plot(x, f(x), label=k)
        a.set_title(title, fontsize=10)
        a.set_xlabel(xl)
        a.set_ylim(0, 1.05)
        a.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ====================== UI ======================
st.set_page_config(page_title="Fuzzy AC Fan Speed", layout="wide")
st.title("Fuzzy Logic Controller: Fan Speed AC")
st.caption("Mamdani max–min inference • defuzzifikasi centroid • EB4504 Fundamentals of Intelligent Systems")

with st.sidebar:
    st.header("Input")
    temp = st.slider("Temperature (°C)", 0.0, 50.0, 32.9, 0.1)
    hum = st.slider("Humidity (%)", 0.0, 100.0, 64.0, 1.0)
    st.markdown("**Rule base**")
    st.dataframe([{"Temp \\ Hum": t, **{h: RULES[(t, h)] for h in HUM}} for t in TEMP],
                 hide_index=True)

res = infer(temp, hum)

c1, c2, c3 = st.columns(3)
c1.metric("Temperature", f"{temp:.1f} °C")
c2.metric("Humidity", f"{hum:.0f} %")
c3.metric("Fan Speed (centroid)", f"{res['crisp']:.4f}")

tab1, tab2, tab3 = st.tabs(["Proses inferensi", "Langkah perhitungan", "Membership function"])

with tab1:
    if res["fired"]:
        st.pyplot(make_figure(temp, hum, res))
    else:
        st.warning("Tidak ada rule yang aktif untuk input ini.")

with tab2:
    st.subheader("1. Fuzzifikasi")
    a, b = st.columns(2)
    a.dataframe([{"Set": k, "mu": round(v, 4)} for k, v in res["mu_t"].items()], hide_index=True)
    b.dataframe([{"Set": k, "mu": round(v, 4)} for k, v in res["mu_h"].items()], hide_index=True)
    st.subheader("2. Rule aktif (AND = min)")
    if res["fired"]:
        st.dataframe([{"Rule": f"IF {t} AND {h} THEN {o}", "min(mu_T, mu_H)": round(w, 4)}
                      for t, h, o, w in res["fired"]], hide_index=True)
    st.subheader("3. Agregasi (max) dan defuzzifikasi centroid")
    st.latex(r"y^* = \frac{\int y\,\mu(y)\,dy}{\int \mu(y)\,dy} = " + f"{res['crisp']:.4f}")

with tab3:
    st.pyplot(plot_mfs())
