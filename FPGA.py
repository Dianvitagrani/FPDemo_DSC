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
IBIS = "#fbceb7"
BUNNY = "#ffe7ff"
CHANGELING = "#f4adcf"
PARIS_PINK = "#d86d9c"
INDIGO = "#a4a2cc"
MAUVE = "#a76e9c"
# warna tambahan yang sinkron (turunan Mauve Memento) untuk teks
CARD = "#FFF6FF"   # tint Bunny Tail untuk kartu/grafik/input
INK = "#3D1F3A"

# paksa tema light langsung dari kode (pengganti config.toml)
for _k, _v in {
    "theme.base": "light",
    "theme.primaryColor": PARIS_PINK,
    "theme.backgroundColor": BUNNY,
    "theme.secondaryBackgroundColor": INDIGO,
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
    .stApp {{ background-color: {BUNNY}; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{ background-color: {INDIGO}; }}
    .stApp, .stApp p, .stApp label, .stApp span, .stApp li, .stApp div,
    [data-testid="stSidebar"] * {{ color: {INK}; }}
    h1, h2, h3, h4 {{ color: {INK}; font-family: Georgia, 'Times New Roman', serif; }}
    /* input, selectbox, number input */
    [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
    .stNumberInput input {{ background-color: {CARD} !important; color: {INK} !important; }}
    [data-baseweb="popover"] ul, [data-baseweb="popover"] li {{ background-color: {CARD} !important; color: {INK} !important; }}
    [data-baseweb="popover"] li:hover {{ background-color: {IBIS} !important; }}
    .stButton > button, .stDownloadButton > button {{
        background-color: {PARIS_PINK}; color: {INK}; border: 2px solid {INK};
        border-radius: 8px; padding: 0.6rem 1.2rem; font-weight: 700;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{ background-color: {CHANGELING}; color: {INK}; border-color: {INK}; }}
    .stButton > button p, .stDownloadButton > button p {{ color: inherit; }}
    .hero {{
        background-color: {PARIS_PINK}; padding: 1.6rem 2rem; border-radius: 12px;
        border-bottom: 8px solid {IBIS}; margin-bottom: 1.2rem;
    }}
    .hero h1 {{ color: {INK}; margin: 0; font-size: 2rem; }}
    .hero p {{ color: {INK}; margin: 0.3rem 0 0 0; font-size: 1.05rem; }}
    .metric-box {{
        background-color: {CHANGELING}; border-radius: 12px; padding: 1rem 1.2rem;
        border-left: 8px solid {PARIS_PINK};
    }}
    .metric-box.blue {{ background-color: {INDIGO}; border-left-color: {MAUVE}; }}
    .metric-box .lbl {{ font-size: 0.85rem; color: {INK}; }}
    .metric-box .val {{ font-size: 1.6rem; font-weight: 700; color: {INK}; }}
    [data-testid="stAlert"] {{ background-color: {IBIS}; border-radius: 12px; }}
    [data-testid="stDataFrame"] {{ border: 2px solid {CHANGELING}; border-radius: 8px; }}
    </style>
    """,
    unsafe_allow_html=True,
)


N_BITS = 8  # jumlah bit per variabel (tetap)
MAX_GEN = 500  # pengaman saja: GA berhenti otomatis saat f <= batas, ini cuma mencegah loop tak berujung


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


def crossover(p1, p2, pc, rng):
    """One-point crossover. Return anak1, anak2, dan keterangan (untuk tabel)."""
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() >= pc:
        return c1, c2, "tidak terjadi (anak = orang tua)", None
    cut = int(rng.integers(1, len(p1)))
    c1[cut:], c2[cut:] = p2[cut:], p1[cut:]
    return c1, c2, f"one-point, titik potong setelah bit ke-{cut}", cut


def mutate(chrom, pm, rng):
    """Return kromosom setelah mutasi dan daftar posisi bit (mulai 1) yang dibalik."""
    flip = rng.random(len(chrom)) < pm
    chrom[flip] ^= 1
    return chrom, [int(i) + 1 for i in np.where(flip)[0]]


def split_bits(c, n_bits):
    """Pisahkan kromosom jadi dua teks: bit untuk x dan bit untuk y."""
    t = "".join(str(int(v)) for v in c)
    return t[:n_bits], t[n_bits:]


def run_ga(pop_size, n_bits, lo, hi, pc, pm, elite, seed, tol):
    rng = np.random.default_rng(seed)
    L = 2 * n_bits
    pop = rng.integers(0, 2, size=(pop_size, L))

    history, snapshots, log = [], {}, []
    for gen in range(MAX_GEN + 1):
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
        order = np.argsort(-fit)
        entry = {"gen": gen, "pop": pop.copy(), "x": x, "y": y, "f": f, "fit": fit,
                 "elite": [int(i) for i in order[:elite]], "pairs": []}
        log.append(entry)

        if f[b] <= tol or gen == MAX_GEN:
            break

        # --- elitisme ---
        new_pop = [pop[i].copy() for i in order[:elite]]

        # --- seleksi + crossover + mutasi ---
        n_need = pop_size - elite
        n_pairs = (n_need + 1) // 2
        ia = roulette(fit, n_pairs, rng)
        ib = roulette(fit, n_pairs, rng)
        for i in range(n_pairs):
            c1, c2, info, cut = crossover(pop[ia[i]], pop[ib[i]], pc, rng)
            after_cx = (c1.copy(), c2.copy())
            c1, m1 = mutate(c1, pm, rng)
            c2, m2 = mutate(c2, pm, rng)
            entry["pairs"].append({"p1": int(ia[i]), "p2": int(ib[i]), "cx": info, "cut": cut,
                                   "cx_kids": after_cx, "mut_kids": (c1.copy(), c2.copy()),
                                   "flips": (m1, m2)})
            new_pop.append(c1)
            new_pop.append(c2)
        pop = np.array(new_pop[:pop_size])

    last = len(log) - 1
    for g in sorted({0, last // 2, last}):
        snapshots[g] = (log[g]["x"].copy(), log[g]["y"].copy())

    final_x, final_y = decode(pop, n_bits, lo, hi)
    return history, snapshots, (final_x, final_y), log


# ----------------------------------------------------------------------------
# PLOT HELPERS
# ----------------------------------------------------------------------------
def col(hist, key):
    return np.array([h[key] for h in hist])


def style_ax(fig, ax):
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    for s in ax.spines.values():
        s.set_color(INK)
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def plot_convergence(hist):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    g, best, mean = col(hist, "Generasi"), col(hist, "Best Fitness"), col(hist, "Mean Fitness")
    ax.plot(g, best, color=PARIS_PINK, lw=2.6, label="Best fitness")
    ax.plot(g, mean, color=INDIGO, lw=2.4, label="Mean fitness")
    ax.fill_between(g, mean, best, color=CHANGELING, alpha=0.7)
    ax.set_xlabel("Generasi")
    ax.set_ylabel("Fitness  1/(1+f)")
    ax.set_title("Konvergensi fitness")
    ax.legend(facecolor=CARD, edgecolor=INK, labelcolor=INK)
    style_ax(fig, ax)
    fig.tight_layout()
    return fig


def plot_error(hist):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    g, f = col(hist, "Generasi"), col(hist, "Best f(x,y)") + 1e-12
    ax.semilogy(g, f, color=PARIS_PINK, lw=2.6)
    ax.fill_between(g, 1e-12, f, color=CHANGELING, alpha=0.8)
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
            "pal", [CARD, INDIGO]), alpha=0.9)
        xs, ys = snapshots[g]
        ax.scatter(xs, ys, s=22, color=IBIS, edgecolor=INK, linewidth=0.7, label="Populasi")
        ax.scatter([1], [3], marker="*", s=240, color=PARIS_PINK, edgecolor=INK, zorder=5, label="Optimum (1, 3)")
        ax.set_title(f"Generasi {g}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        style_ax(fig, ax)
    axes[0][0].legend(facecolor=CARD, edgecolor=INK, labelcolor=INK, fontsize=8, loc="lower right")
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

with st.expander("Rumus yang dipakai", expanded=True):
    st.markdown("**Fungsi yang diminimalkan** (target f = 0):")
    st.latex(r"f(x,y) = (x + 2y - 7)^2 + (2x + y - 5)^2")
    st.markdown("**Bit jadi angka** (n = 8 bit, B = nilai desimal dari bit):")
    st.latex(r"x = x_{min} + (x_{max} - x_{min}) \cdot \frac{B_x}{2^{n} - 1} \qquad y = x_{min} + (x_{max} - x_{min}) \cdot \frac{B_y}{2^{n} - 1}")
    st.markdown("**Fitness** (f kecil, fitness besar):")
    st.latex(r"\text{fitness} = \frac{1}{1 + f(x,y)}")
    st.markdown("**Peluang terpilih pada roulette wheel:**")
    st.latex(r"P_i = \frac{\text{fitness}_i}{\sum_{j=1}^{N} \text{fitness}_j}")
    st.markdown("**Crossover one-point** (titik potong c, panjang kromosom L = 16):")
    st.latex(r"\text{Anak 1} = P1[1..c] + P2[c+1..L] \qquad \text{Anak 2} = P2[1..c] + P1[c+1..L]")
    st.markdown("**Mutasi:** tiap bit dibalik dengan peluang pm (patokan pm = 1/L).")
    st.markdown("**Berhenti** jika:")
    st.latex(r"f_{terbaik} \le \text{batas berhenti}")

with st.sidebar:
    st.header("Parameter GA")
    pop_size = st.slider("Ukuran populasi", 10, 300, 60, 10)
    n_bits = N_BITS
    st.markdown(f"**Bit per variabel:** {N_BITS} (tetap)")
    lo, hi = st.slider("Rentang x dan y", -20.0, 20.0, (-10.0, 10.0), 0.5)
    st.markdown("**Metode seleksi:** Roulette wheel")
    st.markdown("**Metode crossover:** One-point")
    pc = st.slider("Probabilitas crossover (pc)", 0.0, 1.0, 0.8, 0.05)
    L = 2 * n_bits
    pm = st.slider("Probabilitas mutasi per bit (pm)", 0.0, 0.2, round(1 / L, 3), 0.001, format="%.3f")
    elite = st.slider("Jumlah elitisme", 0, 10, 2)
    tol = st.number_input("Berhenti jika f(x,y) ≤", value=1e-2, format="%.0e")
    seed = st.number_input("Random seed", value=42, step=1)
    st.caption(f"GA berhenti otomatis saat f(x,y) ≤ batas (pengaman: maks {MAX_GEN} generasi).")
    st.caption(f"Panjang kromosom = 2 × {n_bits} = {L} bit")

if "result" not in st.session_state:
    st.session_state.result = None

if st.button("Jalankan GA"):
    st.session_state.result = run_ga(
        pop_size, n_bits, lo, hi, pc, pm, min(elite, pop_size), int(seed), tol
    )
    st.session_state.params = (lo, hi)
    st.session_state.cfg = {"n_bits": n_bits, "elite": min(elite, pop_size), "tol": tol}

res = st.session_state.result
if res is None:
    st.info("Atur parameter di sidebar, lalu klik **Jalankan GA**.")
    st.stop()

hist, snaps, final_pop, log = res
cfg = st.session_state.cfg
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

st.subheader("Langkah GA per generasi")
last_gen = len(log) - 1
g = st.slider("Pilih generasi", 0, last_gen, 0) if last_gen > 0 else 0
E = log[g]
nb, n_elite, tol_used = cfg["n_bits"], cfg["elite"], cfg["tol"]
st.caption(f"Generasi {g} dari {last_gen}. Satu kromosom = 16 bit, dipisah jadi kolom Bit x (8 bit) dan Bit y (8 bit).")


def source_label(gen_idx, i):
    """Asal individu No i+1 di generasi gen_idx (hasil replacement generasi sebelumnya)."""
    prev = log[gen_idx - 1]
    if i < len(prev["elite"]):
        return f"elit dari generasi {gen_idx - 1} (No {prev['elite'][i] + 1})"
    c = i - len(prev["elite"])
    return f"anak {c % 2 + 1} dari pasangan {c // 2 + 1}"


tabs = st.tabs(["1. Inisialisasi", "2. Hitung fitness", "3. Seleksi", "4. Crossover",
                "5. Mutasi", "6. Replacement", "7. Cek berhenti"])
t1, t2, t3, t4, t5, t6, t7 = tabs
no_next = "Ini generasi terakhir, jadi tidak ada langkah ini setelahnya."

def gx(c):
    return split_bits(c, nb)[0]


def gy(c):
    return split_bits(c, nb)[1]


def flip_label(pos):
    """Posisi bit 1..16 -> 'x3' atau 'y5' (bit ke-3 milik x, bit ke-5 milik y)."""
    return f"x{pos}" if pos <= nb else f"y{pos - nb}"


with t1:
    st.caption("Slide 12, 14, 15  |  kode: rng.integers(0, 2, ...)")
    if g == 0:
        st.write("Populasi awal dibuat **acak**: tiap bit bernilai 0 atau 1 dengan peluang sama.")
    else:
        st.write(f"Ini bukan generasi awal. Populasi ini adalah hasil langkah 6 (replacement) dari generasi {g - 1}.")
    rows = []
    for i in range(len(E["pop"])):
        row = {"No": i + 1, "Bit x": gx(E["pop"][i]), "Bit y": gy(E["pop"][i])}
        if g > 0:
            row["Asal"] = source_label(g, i)
        rows.append(row)
    st.dataframe(rows, width="stretch", hide_index=True)

with t2:
    st.caption("Slide 16  |  kode: decode, objective, fitness_fn")
    st.write("Bit diubah jadi x dan y, lalu dihitung f(x,y) dan fitness. Kolom 'Hitung ...' menunjukkan rumusnya dengan angka asli.")
    top = 2**nb - 1

    def num(v, d=3):
        """Angka negatif diberi kurung supaya rumusnya tidak ambigu."""
        return f"({v:.{d}f})" if v < 0 else f"{v:.{d}f}"

    span = f"({num(hi_r, 1)} - {num(lo_r, 1)})"
    rows = []
    for i in range(len(E["pop"])):
        xi, yi = float(E["x"][i]), float(E["y"][i])
        bx, by = int(gx(E["pop"][i]), 2), int(gy(E["pop"][i]), 2)
        fi, fiti = float(E["f"][i]), float(E["fit"][i])
        rows.append({
            "No": i + 1, "Bit x": gx(E["pop"][i]), "Bit y": gy(E["pop"][i]),
            "Hitung x": f"{num(lo_r, 1)} + {span} x {bx}/{top} = {xi:.4f}",
            "Hitung y": f"{num(lo_r, 1)} + {span} x {by}/{top} = {yi:.4f}",
            "Hitung f(x,y)": f"({num(xi)} + 2x{num(yi)} - 7)^2 + (2x{num(xi)} + {num(yi)} - 5)^2 = {fi:.5f}",
            "Hitung fitness": f"1 / (1 + {fi:.5f}) = {fiti:.5f}",
        })
    st.dataframe(rows, width="stretch", hide_index=True)

if not E["pairs"]:
    for t in (t3, t4, t5, t6):
        with t:
            st.info(no_next)
else:
    def parents_rows():
        return [{"Pasangan": k + 1,
                 "Orang tua 1": f"No {p['p1'] + 1}", "OT1 bit x": gx(E["pop"][p["p1"]]), "OT1 bit y": gy(E["pop"][p["p1"]]),
                 "Orang tua 2": f"No {p['p2'] + 1}", "OT2 bit x": gx(E["pop"][p["p2"]]), "OT2 bit y": gy(E["pop"][p["p2"]])}
                for k, p in enumerate(E["pairs"])]

    with t3:
        st.caption("Slide 17, 18  |  kode: roulette (dan elitisme di run_ga)")
        total = float(E["fit"].sum())
        st.write("Roulette wheel: peluang terpilih = fitness individu / total fitness. "
                 f"Individu elit ({len(E['elite'])}) disalin langsung ke generasi berikutnya. "
                 f"Total fitness generasi ini = {total:.5f}.")
        st.dataframe(
            [{"No": i + 1, "Fitness": round(float(E["fit"][i]), 5),
              "Hitung peluang": f"{float(E['fit'][i]):.5f} / {total:.5f} = {float(E['fit'][i]) / total * 100:.2f}%",
              "Status": "elit" if i in E["elite"] else ""}
             for i in range(len(E["pop"]))],
            width="stretch", hide_index=True)
        st.write("**Pasangan orang tua yang terpilih:**")
        st.dataframe(parents_rows(), width="stretch", hide_index=True)
    with t4:
        st.caption("Slide 19  |  kode: crossover")
        st.write("One-point: pilih satu titik potong c, lalu tukar bagian ekor dua orang tua. Terjadi dengan peluang pc. "
                 "Bit dihitung urut 1 sampai 16 (8 bit x lalu 8 bit y).")
        st.write("**Orang tua yang dikawinkan:**")
        st.dataframe(parents_rows(), width="stretch", hide_index=True)
        st.write("**Anak hasil crossover:**")
        L = 2 * nb
        crows = []
        for k, p in enumerate(E["pairs"]):
            p1 = "".join(map(str, E["pop"][p["p1"]])); p2 = "".join(map(str, E["pop"][p["p2"]]))
            c = p["cut"]
            if c is None:
                rumus1 = rumus2 = "tidak ada crossover: anak = orang tua"
            else:
                rumus1 = f"OT1[1..{c}] + OT2[{c + 1}..{L}] = {p1[:c]} + {p2[c:]}"
                rumus2 = f"OT2[1..{c}] + OT1[{c + 1}..{L}] = {p2[:c]} + {p1[c:]}"
            crows.append({
                "Pasangan": k + 1, "Titik potong c": str(c) if c is not None else "-",
                "Hitung anak 1": rumus1, "Anak 1 bit x": gx(p["cx_kids"][0]), "Anak 1 bit y": gy(p["cx_kids"][0]),
                "Hitung anak 2": rumus2, "Anak 2 bit x": gx(p["cx_kids"][1]), "Anak 2 bit y": gy(p["cx_kids"][1]),
            })
        st.dataframe(crows, width="stretch", hide_index=True)
    with t5:
        st.caption("Slide 20  |  kode: mutate")
        st.write("Tiap bit anak dibalik dengan peluang pm. Rumus bit yang berubah: bit baru = 1 - bit lama. "
                 "Kolom 'Bit berubah': x3 artinya bit ke-3 milik x, y5 artinya bit ke-5 milik y.")
        mrows = []
        for k, p in enumerate(E["pairs"]):
            for n in (0, 1):
                before = "".join(map(str, p["cx_kids"][n]))
                hitung = ", ".join(
                    f"{flip_label(i)}: 1 - {before[i - 1]} = {1 - int(before[i - 1])}" for i in p["flips"][n]
                ) or "tidak ada bit yang dibalik"
                mrows.append({
                    "Pasangan": k + 1, "Anak": n + 1,
                    "Sebelum bit x": gx(p["cx_kids"][n]), "Sebelum bit y": gy(p["cx_kids"][n]),
                    "Hitung mutasi": hitung,
                    "Sesudah bit x": gx(p["mut_kids"][n]), "Sesudah bit y": gy(p["mut_kids"][n]),
                })
        st.dataframe(mrows, width="stretch", hide_index=True)
    with t6:
        st.caption("Slide 21  |  kode: bagian new_pop di run_ga")
        n_pop = len(E["pop"])
        st.write(f"Populasi lama diganti. Rumus: populasi baru = {len(E['elite'])} elit + {n_pop - len(E['elite'])} anak = {n_pop} individu. "
                 f"Ini populasi **generasi {g + 1}**:")
        nxt = log[g + 1]
        st.dataframe(
            [{"No": i + 1, "Asal": source_label(g + 1, i),
              "Bit x": gx(nxt["pop"][i]), "Bit y": gy(nxt["pop"][i])}
             for i in range(len(nxt["pop"]))],
            width="stretch", hide_index=True)

with t7:
    st.caption("Slide 21  |  kode: if f[b] <= tol")
    best_f = float(hist[g]["Best f(x,y)"])
    ok = best_f <= tol_used
    if ok:
        decision = "BERHENTI: f terbaik sudah di bawah atau sama dengan batas."
    elif g == last_gen:
        decision = f"BERHENTI: mencapai batas pengaman {MAX_GEN} generasi."
    else:
        decision = f"LANJUT ke generasi {g + 1} (ulang dari langkah 2 dengan populasi baru)."
    st.dataframe(
        [{"Generasi": g, "f terbaik": f"{best_f:.5f}", "Batas berhenti": f"{tol_used:g}",
          "Hitung": f"{best_f:.5f} <= {tol_used:g} ? " + ("ya" if ok else "tidak"),
          "Keputusan": decision}],
        width="stretch", hide_index=True)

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
