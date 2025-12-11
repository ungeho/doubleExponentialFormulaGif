import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import os

# ============================================================
# Output folders
# ============================================================
os.makedirs("./img/gif", exist_ok=True)
os.makedirs("./img/png_de", exist_ok=True)

# ============================================================
# Original integrand: f(x) = 1 / sqrt(x) on [0, 1]
# True value: ∫_0^1 x^(-1/2) dx = 2
# ============================================================


def f(x):
    # avoid x = 0 to prevent division by zero
    eps = 1e-15
    x = np.clip(x, eps, 1.0)
    return 1.0 / np.sqrt(x)


true_value = 2.0

# ============================================================
# DE transform for [0, 1]
# x = phi(t) = 0.5 * (1 + tanh((π/2)*sinh(t)))
# ============================================================


def phi(t):
    return 0.5 * (1.0 + np.tanh((np.pi / 2.0) * np.sinh(t)))


def dphi_dt(t):
    s = np.sinh(t)
    c = np.cosh(t)
    u = (np.pi / 2.0) * s
    cu = np.cosh(u)
    sech2_u = 1.0 / (cu * cu)          # sech^2(u)
    return 0.5 * (np.pi / 2.0) * c * sech2_u


def g(t):
    x = phi(t)
    return f(x) * dphi_dt(t)

# ============================================================
# DE "trapezoidal" rule:
# I_n = h * sum_{i=-n}^{n} f(phi(i*h)) * phi'(i*h)
# with h = log(3n) / n
# ============================================================


def de_trapezoid(N):
    h = np.log(3.0 * N) / N
    i = np.arange(-N, N + 1)
    t = i * h
    vals = g(t)
    approx = h * np.sum(vals)
    return approx, h, t, vals

# ============================================================
# Animation setup
# ============================================================


# phases:
n_phase1 = 3   # show original f(x)
n_phase2 = 3   # show transformed g(t)
N_values = [2, 4, 6, 8, 10, 15, 20, 25, 30, 35]   # N for DE rule
n_phase3 = len(N_values)

total_frames = n_phase1 + n_phase2 + n_phase3

# ---- original f(x) (make it visually smaller) ----
x_fine = np.linspace(1e-4, 1.0, 400)
y_fine = f(x_fine)
ymax_f_plot = 20.0  # clip y-axis for visibility

# ---- g(t) range (use N_max for plotting) ----
N_max = max(N_values)
T = np.log(3.0 * N_max)          # because N*h = log(3N)
t_fine = np.linspace(-T, T, 600)
g_fine = g(t_fine)

finite_mask = np.isfinite(g_fine)
gmax = np.max(g_fine[finite_mask]) if finite_mask.any() else 1.0

fig, ax = plt.subplots(figsize=(7, 4))


def update(frame):
    ax.clear()

    if frame < n_phase1:
        # ------------------------------
        # Phase 1: original integrand f(x)
        # ------------------------------
        ax.plot(x_fine, y_fine, label="f(x) = 1/sqrt(x)")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, ymax_f_plot)
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.set_title("Original integrand on [0, 1]")
        ax.legend(loc="upper right")
        ax.grid(True)

    elif frame < n_phase1 + n_phase2:
        # ------------------------------
        # Phase 2: transformed integrand g(t)
        # ------------------------------
        ax.plot(t_fine, g_fine, label="g(t) = f(phi(t)) * phi'(t)")
        ax.set_xlim(-T, T)
        ax.set_ylim(0.0, gmax * 1.1)
        ax.set_xlabel("t")
        ax.set_ylabel("g(t)")
        ax.set_title("After DE transform (no trapezoids yet)")
        ax.legend(loc="upper right")
        ax.grid(True)

    else:
        # ------------------------------
        # Phase 3: g(t) with DE trapezoid rule
        # ------------------------------
        idx = frame - (n_phase1 + n_phase2)
        N = N_values[idx]

        approx, h, t_samples, g_samples = de_trapezoid(N)

        # base curve
        ax.plot(t_fine, g_fine, label="g(t) = f(phi(t)) * phi'(t)")

        # trapezoids
        for i in range(len(t_samples) - 1):
            t0, t1 = t_samples[i], t_samples[i + 1]
            g0, g1 = g_samples[i], g_samples[i + 1]
            xs = [t0, t0, t1, t1]
            ys = [0.0, g0, g1, 0.0]
            ax.fill(xs, ys, alpha=0.3)

        # nodes (orange)
        ax.plot(t_samples, g_samples, "o-", label="DE nodes")

        # highlight endpoints on the t-axis (green)
        ax.plot([t_samples[0], t_samples[-1]], [0.0, 0.0],
                "o", color="green", markersize=7)

        error = abs(true_value - approx)

        ax.set_xlim(-T, T)
        ax.set_ylim(0.0, gmax * 1.1)
        ax.set_xlabel("t")
        ax.set_ylabel("g(t)")
        ax.set_title(
            "DE transform + DE trapezoid rule\n"
            f"N = {N}, h = {h:.3f}, approx = {approx:.8f}, "
            f"true = {true_value:.8f}, error = {error:.2e}"
        )
        ax.legend(loc="upper right")
        ax.grid(True)

    # optional: save each frame
    fig.savefig(f"./img/png_de/frame_{frame:03d}.png", dpi=150)


# Create animation
anim = FuncAnimation(
    fig,
    update,
    frames=total_frames,
    interval=1000,   # ms per frame
    repeat=True
)

gif_path = "./img/gif/de_transform_1_over_sqrtx.gif"
anim.save(gif_path, writer=PillowWriter(fps=1))

print("Saved GIF:", gif_path)
print("Saved PNG frames in ./img/png_de/")
