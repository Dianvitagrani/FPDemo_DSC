"""
Genetic Algorithm - optimasi x dan y untuk persamaan
    f(x, y) = (x + 2y - 7)^2 + (2x + y - 5)^2 = 0
Solusi analitik: x = 1, y = 3  (f = 0)

Jalankan:  streamlit run ga_app.py
Library :  pip install streamlit numpy matplotlib
"""

import numpy as np
import csv
import io
import streamlit as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# PALETTE
# ----------------------------------------------------------------------------
RASPBERRY = "#F2619C"   # Raspberry Rose
LILAC = "#E7BEF8"       # Soft Lilac
BLUEBERRY = "#93ABD9"   # Blueberry Milk
LEMON = "#EDE986"       # Lemon Cream
# warna tambahan yang sinkron (turunan palette)
BG = "#FDFBE6"          # tint Lemon Cream, untuk background
INK = "#3B1E54"         # Grape Ink, untuk teks (kontras tinggi)

# paksa tema light langsung dari kode (pengganti config.toml)
for _k, _v in {
    "theme.base": "light",
    "theme.primaryColor": RASPBERRY,
    "theme.backgroundColor": LEMON,
    "theme.secondaryBackgroundColor": LILAC,
    "theme.textColor": INK,
}.items():
    try:
        st._config.set_option(_k, _v)
    except Exception:
        pass

st.set_page_config(page_title="Genetic Algorithm", page_icon="🧬", layout="wide")

st.markdown(
    f"""
    <style>
    :root {{ color-scheme: light; }}
    .stApp {{ background-color: {LEMON}; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{ background-color: {LILAC}; }}
    .stApp, .stApp p, .stApp label, .stApp span, .stApp li, .stApp div,
    [data-testid="stSidebar"] * {{ color: {INK}; }}
    h1, h2, h3, h4 {{ color: {INK}; font-family: Georgia, 'Times New Roman', serif; }}
    /* input, selectbox, number input */
    [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
    .stNumberInput input {{ background-color: {BG} !important; color: {INK} !important; }}
    [data-baseweb="popover"] ul, [data-baseweb="popover"] li {{ background-color: {BG} !important; color: {INK} !important; }}
    [data-baseweb="popover"] li:hover {{ background-color: {LEMON} !important; }}
    .stButton > button, .stDownloadButton > button {{
        background-color: {RASPBERRY}; color: {INK}; border: 2px solid {INK};
        border-radius: 8px; padding: 0.6rem 1.2rem; font-weight: 700;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{ background-color: {LILAC}; color: {INK}; border-color: {INK}; }}
    .stButton > button p, .stDownloadButton > button p {{ color: inherit; }}
    .hero {{
        background-color: {RASPBERRY}; padding: 1.6rem 2rem; border-radius: 12px;
        border-bottom: 8px solid {BLUEBERRY}; margin-bottom: 1.2rem;
    }}
    .hero h1 {{ color: {INK}; margin: 0; font-size: 2rem; }}
    .hero p {{ color: {INK}; margin: 0.3rem 0 0 0; font-size: 1.05rem; }}
    .metric-box {{
        background-color: {LILAC}; border-radius: 12px; padding: 1rem 1.2rem;
        border-left: 8px solid {RASPBERRY};
    }}
    .metric-box.blue {{ background-color: {BLUEBERRY}; border-left-color: {LEMON}; }}
    .metric-box .lbl {{ font-size: 0.85rem; color: {INK}; }}
    .metric-box .val {{ font-size: 1.6rem; font-weight: 700; color: {INK}; }}
    [data-testid="stAlert"] {{ background-color: {BLUEBERRY}; border-radius: 12px; }}
    [data-testid="stDataFrame"] {{ border: 2px solid {LILAC}; border-radius: 8px; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# GENETIC ALGORITHM
# ----------------------------------------------------------------------------
def objective(x, y):
    """f(x,y) yang ingin diminimalkan (target = 0)."""
    return (x + 2 * y - 7) ** 2 + (2 * x + y - 5) ** 2


def fitness_fn(x, y):
    """Semakin kecil f, semakin besar fitness (maksimum = 1 saat f = 0)."""
    return 1.0 / (1.0 + objective(x, y))


def decode(pop, n_bits, lo, hi):
    """Biner -> real. pop shape: (N, 2*n_bits). Gen pertama x, gen kedua y."""
    weights = 2 ** np.arange(n_bits - 1, -1, -1)
    max_int = 2**n_bits - 1
    xi = pop[:, :n_bits] @ weights
    yi = pop[:, n_bits:] @ weights
    x = lo + (hi - lo) * xi / max_int
    y = lo + (hi - lo) * yi / max_int
    return x, y


def roulette(fit, n, rng):
    p = fit / fit.sum()
    return rng.choice(len(fit), size=n, p=p)


def tournament(fit, n, rng, k=3):
    idx = rng.integers(0, len(fit), size=(n, k))
    return idx[np.arange(n), np.argmax(fit[idx], axis=1)]


def crossover(p1, p2, pc, kind, rng):
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() >= pc:
        return c1, c2
    L = len(p1)
    if kind == "One-point":
        cut = rng.integers(1, L)
        c1[cut:], c2[cut:] = p2[cut:], p1[cut:]
    elif kind == "Two-point":
        a, b = sorted(rng.choice(np.arange(1, L), size=2, replace=False))
        c1[a:b], c2[a:b] = p2[a:b], p1[a:b]
    else:  # Uniform
        mask = rng.random(L) < 0.5
        c1[mask], c2[mask] = p2[mask], p1[mask]
    return c1, c2


def mutate(chrom, pm, rng):
    flip = rng.random(len(chrom)) < pm
    chrom[flip] ^= 1
    return chrom


def run_ga(pop_size, n_gen, n_bits, lo, hi, pc, pm, sel, cx, elite, seed, tol):
    rng = np.random.default_rng(seed)
    L = 2 * n_bits
    pop = rng.integers(0, 2, size=(pop_size, L))

    history, snapshots = [], {}
    for gen in range(n_gen + 1):
        x, y = decode(pop, n_bits, lo, hi)
        fit = fitness_fn(x, y)
        f = objective(x, y)
        b = np.argmax(fit)
        history.append(
            {
                "Generasi": gen,
                "Best x": x[b],
                "Best y": y[b],
                "Best f(x,y)": f[b],
                "Best Fitness": fit[b],
                "Mean Fitness": fit.mean(),
            }
        )
        if gen in (0, n_gen // 2, n_gen):
            snapshots[gen] = (x.copy(), y.copy())

        if f[b] <= tol or gen == n_gen:
            snapshots[gen] = (x.copy(), y.copy())
            break

        # --- elitisme ---
        order = np.argsort(-fit)
        new_pop = [pop[i].copy() for i in order[:elite]]

        # --- seleksi + crossover + mutasi ---
        n_need = pop_size - elite
        n_pairs = (n_need + 1) // 2
        picker = roulette if sel == "Roulette wheel" else tournament
        pa = pop[picker(fit, n_pairs, rng)]
        pb = pop[picker(fit, n_pairs, rng)]
        for i in range(n_pairs):
            c1, c2 = crossover(pa[i], pb[i], pc, cx, rng)
            new_pop.append(mutate(c1, pm, rng))
            new_pop.append(mutate(c2, pm, rng))
        pop = np.array(new_pop[:pop_size])

    final_x, final_y = decode(pop, n_bits, lo, hi)
    return history, snapshots, (final_x, final_y)


# ----------------------------------------------------------------------------
# PLOT HELPERS
# ----------------------------------------------------------------------------
def col(hist, key):
    return np.array([h[key] for h in hist])


def style_ax(fig, ax):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(INK)
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def plot_convergence(hist):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    g, best, mean = col(hist, "Generasi"), col(hist, "Best Fitness"), col(hist, "Mean Fitness")
    ax.plot(g, best, color=RASPBERRY, lw=2.6, label="Best fitness")
    ax.plot(g, mean, color=BLUEBERRY, lw=2.4, label="Mean fitness")
    ax.fill_between(g, mean, best, color=LILAC, alpha=0.7)
    ax.set_xlabel("Generasi")
    ax.set_ylabel("Fitness  1/(1+f)")
    ax.set_title("Konvergensi fitness")
    ax.legend(facecolor=BG, edgecolor=INK, labelcolor=INK)
    style_ax(fig, ax)
    fig.tight_layout()
    return fig


def plot_error(hist):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    g, f = col(hist, "Generasi"), col(hist, "Best f(x,y)") + 1e-12
    ax.semilogy(g, f, color=RASPBERRY, lw=2.6)
    ax.fill_between(g, 1e-12, f, color=LILAC, alpha=0.8)
    ax.set_xlabel("Generasi")
    ax.set_ylabel("f(x,y)  (skala log)")
    ax.set_title("Nilai persamaan terbaik per generasi")
    style_ax(fig, ax)
    fig.tight_layout()
    return fig


def plot_population(snapshots, lo, hi, best_xy):
    gens = sorted(snapshots)
    fig, axes = plt.subplots(1, len(gens), figsize=(4.2 * len(gens), 4), squeeze=False)
    gx = np.linspace(lo, hi, 200)
    X, Y = np.meshgrid(gx, gx)
    Z = np.log10(objective(X, Y) + 1e-3)
    for ax, g in zip(axes[0], gens):
        ax.contourf(X, Y, Z, levels=14, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "pal", [BG, BLUEBERRY]), alpha=0.9)
        xs, ys = snapshots[g]
        ax.scatter(xs, ys, s=22, color=LILAC, edgecolor=INK, linewidth=0.7, label="Populasi")
        ax.scatter([1], [3], marker="*", s=240, color=RASPBERRY, edgecolor=INK, zorder=5, label="Optimum (1, 3)")
        ax.set_title(f"Generasi {g}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        style_ax(fig, ax)
    axes[0][0].legend(facecolor=BG, edgecolor=INK, labelcolor=INK, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def metric(label, value, blue=False):
    cls = "metric-box blue" if blue else "metric-box"
    st.markdown(
        f'<div class="{cls}"><div class="lbl">{label}</div><div class="val">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>Genetic Algorithm Optimizer</h1>
      <p>Mencari x dan y yang membuat (x + 2y − 7)² + (2x + y − 5)² = 0</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Parameter GA")
    pop_size = st.slider("Ukuran populasi", 10, 300, 60, 10)
    n_gen = st.slider("Maksimum generasi", 10, 500, 100, 10)
    n_bits = st.slider("Bit per variabel", 8, 24, 16)
    lo, hi = st.slider("Rentang x dan y", -20.0, 20.0, (-10.0, 10.0), 0.5)
    sel = st.selectbox("Metode seleksi", ["Roulette wheel", "Tournament"])
    cx = st.selectbox("Metode crossover", ["One-point", "Two-point", "Uniform"])
    pc = st.slider("Probabilitas crossover (pc)", 0.0, 1.0, 0.8, 0.05)
    L = 2 * n_bits
    pm = st.slider("Probabilitas mutasi per bit (pm)", 0.0, 0.2, round(1 / L, 3), 0.001, format="%.3f")
    elite = st.slider("Jumlah elitisme", 0, 10, 2)
    tol = st.number_input("Berhenti jika f(x,y) ≤", value=1e-6, format="%.0e")
    seed = st.number_input("Random seed", value=42, step=1)
    st.caption(f"Panjang kromosom = 2 × {n_bits} = {L} bit")

if "result" not in st.session_state:
    st.session_state.result = None

if st.button("Jalankan GA"):
    st.session_state.result = run_ga(
        pop_size, n_gen, n_bits, lo, hi, pc, pm, sel, cx, min(elite, pop_size), int(seed), tol
    )
    st.session_state.params = (lo, hi)

res = st.session_state.result
if res is None:
    st.info("Atur parameter di sidebar, lalu klik **Jalankan GA**.")
    st.stop()

hist, snaps, final_pop = res
lo_r, hi_r = st.session_state.params
best = hist[-1]

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric("Best x", f"{best['Best x']:.5f}")
with c2:
    metric("Best y", f"{best['Best y']:.5f}", blue=True)
with c3:
    metric("f(x, y)", f"{best['Best f(x,y)']:.3e}")
with c4:
    metric("Generasi berjalan", f"{int(best['Generasi'])}", blue=True)

st.caption("Solusi analitik: x = 1 dan y = 3. Selisih terhadap hasil GA: "
           f"|Δx| = {abs(best['Best x'] - 1):.5f}, |Δy| = {abs(best['Best y'] - 3):.5f}")

st.subheader("Konvergensi")
col_a, col_b = st.columns(2)
with col_a:
    st.pyplot(plot_convergence(hist))
with col_b:
    st.pyplot(plot_error(hist))

st.subheader("Sebaran populasi pada peta f(x, y)")
st.pyplot(plot_population(snaps, lo_r, hi_r, (best["Best x"], best["Best y"])))

st.subheader("Riwayat per generasi")
st.dataframe(
    [{k: (round(v, 8) if isinstance(v, float) else v) for k, v in h.items()} for h in hist],
    width="stretch",
    hide_index=True,
)

buf = io.StringIO()
writer = csv.DictWriter(buf, fieldnames=list(hist[0].keys()))
writer.writeheader()
writer.writerows(hist)
st.download_button(
    "Unduh riwayat (CSV)",
    buf.getvalue().encode("utf-8"),
    file_name="ga_history.csv",
    mime="text/csv",
)
