"""
test_meeting_space_ddpm.py
==========================

Shared noisy-space test:

    MMD(q_t(Pool L), q_{T-t}(Pool U))

This tests whether clean labeled Pool L and noisy unlabeled Pool U
can be brought close in a common corrupted space.

Representations tested:
    - raw_flattened_4ch
    - standardized_flattened_4ch
    - compact_features
    - compact_features_global_z

Schedulers tested:
    - cosine
    - linear

Outputs:
    outputs_meeting_space_ddpm/
        meeting_space_curve.csv
        meeting_space_summary.txt
        figure_meeting_overlay.png
        figure_meeting_panels.png
        figure_meeting_noise_support.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import cdist

try:
    import openpyxl  # noqa: F401
except Exception:
    pass


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
POOL_L_DIR = "pool_L"
POOL_U_DIR = "pool_U"
OUTPUT_DIR = "outputs_meeting_space_ddpm"

MAX_W = 98
MIN_W = 60
T_DIFFUSION = 1000
MMD_STEP = 25
S_COSINE = 0.008
N_REPEATS = 8
RANDOM_SEED = 42

BETA_START = 1e-4
BETA_END = 2e-2

CSV_CHANNEL_MAP = {
    "ch9":  "ch610",
    "ch12": "ch705",
    "ch15": "ch810",
    "ch18": "ch940",
}

WL_COLUMN_MAP = {
    "610nm": "ch610",
    "705nm": "ch705",
    "810nm": "ch810",
    "940nm": "ch940",
}

KEY_CHANNELS = ["ch610", "ch705", "ch810", "ch940"]
N_CHANNELS = len(KEY_CHANNELS)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# FILE LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_pool_l_file(filepath):
    fname = os.path.basename(filepath)
    ext = os.path.splitext(filepath)[1].lower()

    try:
        if ext == ".xlsx":
            df = pd.read_excel(filepath, engine="openpyxl")
            missing = [c for c in WL_COLUMN_MAP if c not in df.columns]
            if missing:
                warnings.warn(f"[Pool L] {fname}: missing {missing} — skipping")
                return None
            df = df[list(WL_COLUMN_MAP.keys())].rename(columns=WL_COLUMN_MAP)

        elif ext == ".csv":
            df = pd.read_csv(filepath)
            if df.empty:
                warnings.warn(f"[Pool L] {fname}: empty CSV — skipping")
                return None

            first_col = df.columns[0].strip().lower()
            if first_col == "timestamp":
                missing = [c for c in CSV_CHANNEL_MAP if c not in df.columns]
                if missing:
                    warnings.warn(f"[Pool L] {fname}: missing {missing} — skipping")
                    return None
                df = df[list(CSV_CHANNEL_MAP.keys())].rename(columns=CSV_CHANNEL_MAP)

            elif "610nm" in df.columns:
                missing = [c for c in WL_COLUMN_MAP if c not in df.columns]
                if missing:
                    warnings.warn(f"[Pool L] {fname}: missing {missing} — skipping")
                    return None
                df = df[list(WL_COLUMN_MAP.keys())].rename(columns=WL_COLUMN_MAP)

            else:
                warnings.warn(f"[Pool L] {fname}: unrecognized columns — skipping")
                return None
        else:
            return None

        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        if df.empty:
            warnings.warn(f"[Pool L] {fname}: no numeric rows after cleaning — skipping")
            return None

        return df[KEY_CHANNELS].copy()

    except Exception as exc:
        warnings.warn(f"[Pool L] {fname}: read error — {exc} — skipping")
        return None


def load_pool_u_file(filepath):
    fname = os.path.basename(filepath)

    try:
        df = pd.read_csv(filepath)
        if df.empty or df.columns[0].strip().lower() != "timestamp":
            warnings.warn(f"[Pool U] {fname}: invalid format — skipping")
            return None

        missing = [c for c in CSV_CHANNEL_MAP if c not in df.columns]
        if missing:
            warnings.warn(f"[Pool U] {fname}: missing {missing} — skipping")
            return None

        df = df[list(CSV_CHANNEL_MAP.keys())].rename(columns=CSV_CHANNEL_MAP)
        df = df.apply(pd.to_numeric, errors="coerce").dropna()

        if df.empty:
            warnings.warn(f"[Pool U] {fname}: no numeric rows after cleaning — skipping")
            return None

        return df[KEY_CHANNELS].copy()

    except Exception as exc:
        warnings.warn(f"[Pool U] {fname}: read error — {exc} — skipping")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# WINDOWING
# ─────────────────────────────────────────────────────────────────────────────
def resample_to_W(arr, W):
    n = len(arr)
    if n == W:
        return arr.copy()
    idx = np.linspace(0, n - 1, W).astype(int)
    return arr[idx]


def tile_pool_u(df, W):
    n = len(df)
    n_windows = n // W
    if n_windows == 0:
        return None
    arr = df.values[: n_windows * W].astype(np.float64)
    return arr.reshape(n_windows, W, N_CHANNELS)


# ─────────────────────────────────────────────────────────────────────────────
# REPRESENTATIONS
# ─────────────────────────────────────────────────────────────────────────────
def to_flat_chm(X):
    return X.transpose(0, 2, 1).reshape(len(X), -1).astype(np.float64)


def per_window_channel_standardize(X, eps=1e-8):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + eps
    return (X - mu) / sd


def pairwise_corr_features(X, eps=1e-8):
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    feats = []
    for n in range(len(X)):
        row = []
        for i, j in pairs:
            xi = X[n, :, i]
            xj = X[n, :, j]
            si = xi.std()
            sj = xj.std()
            if si < eps or sj < eps:
                row.append(0.0)
            else:
                row.append(float(np.corrcoef(xi, xj)[0, 1]))
        feats.append(row)
    return np.array(feats, dtype=np.float64)


def extract_compact_features(X):
    means = X.mean(axis=1)
    stds = X.std(axis=1)
    dX = np.diff(X, axis=1)
    delta_vars = dX.var(axis=1)
    corrs = pairwise_corr_features(X)
    return np.concatenate([means, stds, delta_vars, corrs], axis=1)


def fit_global_z(F):
    mu = F.mean(axis=0, keepdims=True)
    sd = F.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def apply_global_z(F, mu, sd):
    return (F - mu) / sd


def build_representation_functions():
    def raw_flattened_4ch(X, fit_stats=None):
        return to_flat_chm(X), None

    def standardized_flattened_4ch(X, fit_stats=None):
        return to_flat_chm(per_window_channel_standardize(X)), None

    def compact_features(X, fit_stats=None):
        return extract_compact_features(X), None

    def compact_features_global_z(X, fit_stats=None):
        F = extract_compact_features(X)
        if fit_stats is None:
            mu, sd = fit_global_z(F)
            return apply_global_z(F, mu, sd), {"mu": mu, "sd": sd}
        return apply_global_z(F, fit_stats["mu"], fit_stats["sd"]), fit_stats

    return {
        "raw_flattened_4ch": raw_flattened_4ch,
        "standardized_flattened_4ch": standardized_flattened_4ch,
        "compact_features": compact_features,
        "compact_features_global_z": compact_features_global_z,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MMD
# ─────────────────────────────────────────────────────────────────────────────
def compute_gamma(X_all, max_samples=500):
    rng = np.random.default_rng(0)
    if len(X_all) > max_samples:
        idx = rng.choice(len(X_all), max_samples, replace=False)
        X_sub = X_all[idx]
    else:
        X_sub = X_all

    dmat = pairwise_distances(X_sub, metric="euclidean")
    vals = dmat[dmat > 0]
    med = np.median(vals)
    return float(1.0 / (2.0 * med**2)) if med > 0 else 1.0


def compute_mmd_squared(X, Y, gamma):
    def rbf(A, B):
        return np.exp(-gamma * cdist(A, B, metric="sqeuclidean"))

    Kxx = rbf(X, X)
    Kyy = rbf(Y, Y)
    Kxy = rbf(X, Y)

    n, m = len(X), len(Y)
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)

    mmd2 = (
        Kxx.sum() / (n * (n - 1))
        + Kyy.sum() / (m * (m - 1))
        - 2.0 * Kxy.mean()
    )
    return float(mmd2)


# ─────────────────────────────────────────────────────────────────────────────
# SCHEDULES
# ─────────────────────────────────────────────────────────────────────────────
def build_alphas_bar_cosine(T, s=S_COSINE):
    t_arr = np.arange(T + 1, dtype=np.float64)
    f_t = np.cos((t_arr / T + s) / (1.0 + s) * np.pi / 2.0) ** 2
    return f_t / f_t[0]


def build_alphas_bar_linear(T, beta_start=BETA_START, beta_end=BETA_END):
    betas = np.linspace(beta_start, beta_end, T, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bar = np.concatenate([[1.0], np.cumprod(alphas)])
    return alpha_bar


def forward_diffuse_tensor(X, alpha_bar, rng):
    eps = rng.standard_normal(X.shape)
    return np.sqrt(alpha_bar) * X + np.sqrt(1.0 - alpha_bar) * eps


# ─────────────────────────────────────────────────────────────────────────────
# CORE TEST
# ─────────────────────────────────────────────────────────────────────────────
def interpret_best_idx(best_idx, n_steps):
    if best_idx == 0:
        return "Minimum at t=0: domains are already closest before additional corruption."
    if best_idx == n_steps - 1:
        return "Minimum at largest t: both domains keep moving closer as corruption increases; tested range may still be insufficient."
    return "Interior minimum: this supports a shared noisy meeting space at an intermediate timestep."


def prepare_rep_pair(X_L, X_U, rep_name, rep_fn):
    if rep_name == "compact_features_global_z":
        Z_L, fit_stats = rep_fn(X_L, fit_stats=None)
        Z_U, _ = rep_fn(X_U, fit_stats=fit_stats)
        return Z_L, Z_U, fit_stats
    Z_L, _ = rep_fn(X_L, fit_stats=None)
    Z_U, _ = rep_fn(X_U, fit_stats=None)
    return Z_L, Z_U, None


def run_meeting_test(X_L, X_U, rep_name, rep_fn, schedule_name, alphas_bar, timesteps):
    Z_L0, Z_U0, fit_stats = prepare_rep_pair(X_L, X_U, rep_name, rep_fn)
    gamma = compute_gamma(np.vstack([Z_L0, Z_U0]), max_samples=500)
    raw_mmd = compute_mmd_squared(Z_L0, Z_U0, gamma)

    rows = []
    curves = []

    for r in range(N_REPEATS):
        rng = np.random.default_rng(RANDOM_SEED + r)
        curve = []

        for t in timesteps:
            t_u = T_DIFFUSION - t
            a_l = alphas_bar[t]
            a_u = alphas_bar[t_u]

            X_L_t = forward_diffuse_tensor(X_L, a_l, rng)
            X_U_t = forward_diffuse_tensor(X_U, a_u, rng)

            if rep_name == "compact_features_global_z":
                Z_L_t, _ = rep_fn(X_L_t, fit_stats=fit_stats)
                Z_U_t, _ = rep_fn(X_U_t, fit_stats=fit_stats)
            else:
                Z_L_t, _ = rep_fn(X_L_t, fit_stats=None)
                Z_U_t, _ = rep_fn(X_U_t, fit_stats=None)

            mmd2_t = compute_mmd_squared(Z_L_t, Z_U_t, gamma)
            curve.append(mmd2_t)

            rows.append({
                "schedule": schedule_name,
                "representation": rep_name,
                "repeat": r,
                "t_L": t,
                "t_U": t_u,
                "alpha_bar_L": float(a_l),
                "alpha_bar_U": float(a_u),
                "noise_fraction_L": float(1.0 - a_l),
                "noise_fraction_U": float(1.0 - a_u),
                "mmd2": float(mmd2_t),
            })

        curves.append(curve)

    curves = np.array(curves)
    mean_curve = curves.mean(axis=0)
    std_curve = curves.std(axis=0)

    best_idx = int(np.argmin(mean_curve))
    t_star = timesteps[best_idx]
    t_u_star = T_DIFFUSION - t_star
    alpha_star_L = float(alphas_bar[t_star])
    alpha_star_U = float(alphas_bar[t_u_star])
    mmd_star = float(mean_curve[best_idx])

    return {
        "rows": rows,
        "gamma": gamma,
        "raw_mmd": raw_mmd,
        "mean_curve": mean_curve,
        "std_curve": std_curve,
        "t_star": t_star,
        "t_u_star": t_u_star,
        "alpha_star_L": alpha_star_L,
        "alpha_star_U": alpha_star_U,
        "mmd_star": mmd_star,
        "interpretation": interpret_best_idx(best_idx, len(timesteps)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    np.random.seed(RANDOM_SEED)

    # Pool L
    l_raw = []
    for fname in sorted(os.listdir(POOL_L_DIR)):
        if os.path.splitext(fname)[1].lower() not in (".csv", ".xlsx"):
            continue
        df = load_pool_l_file(os.path.join(POOL_L_DIR, fname))
        if df is None:
            continue
        l_raw.append((df.values.astype(np.float64), fname))

    if not l_raw:
        raise RuntimeError("No valid Pool L files found.")

    min_rows_val = min(len(arr) for arr, _ in l_raw)
    W = min(min_rows_val, MAX_W)
    if W < MIN_W:
        raise RuntimeError(f"W={W} is below MIN_W={MIN_W}")

    X_L = np.stack([resample_to_W(arr, W) for arr, _ in l_raw], axis=0)
    N_L = len(X_L)

    # Pool U
    u_chunks = []
    for fname in sorted(os.listdir(POOL_U_DIR)):
        if not fname.lower().endswith(".csv"):
            continue
        df = load_pool_u_file(os.path.join(POOL_U_DIR, fname))
        if df is None:
            continue
        chunk = tile_pool_u(df, W)
        if chunk is not None and len(chunk) > 0:
            u_chunks.append(chunk)

    if not u_chunks:
        raise RuntimeError("No valid Pool U files found.")

    X_U = np.concatenate(u_chunks, axis=0)
    N_U = len(X_U)

    # Supporting noise stats
    L_ww_std = np.array([X_L[:, :, ci].std(axis=1).mean() for ci in range(N_CHANNELS)])
    U_ww_std = np.array([X_U[:, :, ci].std(axis=1).mean() for ci in range(N_CHANNELS)])
    noise_ratio = U_ww_std / (L_ww_std + 1e-12)
    noise_ratio_mean = float(noise_ratio.mean())

    timesteps = list(range(0, T_DIFFUSION + 1, MMD_STEP))
    schedules = {
        "cosine": build_alphas_bar_cosine(T_DIFFUSION, s=S_COSINE),
        "linear": build_alphas_bar_linear(T_DIFFUSION, beta_start=BETA_START, beta_end=BETA_END),
    }
    rep_defs = build_representation_functions()

    results = {}
    all_rows = []

    for sched_name, alphas_bar in schedules.items():
        results[sched_name] = {}
        for rep_name, rep_fn in rep_defs.items():
            res = run_meeting_test(X_L, X_U, rep_name, rep_fn, sched_name, alphas_bar, timesteps)
            results[sched_name][rep_name] = res
            all_rows.extend(res["rows"])

    # CSV
    pd.DataFrame(all_rows).to_csv(
        os.path.join(OUTPUT_DIR, "meeting_space_curve.csv"),
        index=False
    )

    # Overlay plots
    rep_colors = {
        "raw_flattened_4ch": "steelblue",
        "standardized_flattened_4ch": "darkorange",
        "compact_features": "forestgreen",
        "compact_features_global_z": "purple",
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)
    for ax, sched_name in zip(axes, ["cosine", "linear"]):
        for rep_name in rep_defs.keys():
            res = results[sched_name][rep_name]
            ax.plot(
                timesteps,
                res["mean_curve"],
                color=rep_colors[rep_name],
                linewidth=2.2,
                label=f"{rep_name} (tL={res['t_star']}, tU={res['t_u_star']})"
            )
            ax.fill_between(
                timesteps,
                res["mean_curve"] - res["std_curve"],
                res["mean_curve"] + res["std_curve"],
                color=rep_colors[rep_name],
                alpha=0.10
            )
        ax.set_title(f"{sched_name} schedule")
        ax.set_xlabel("t applied to Pool L  (Pool U gets T-t)")
        ax.set_ylabel(r"MMD$^2(q_t(\mathrm{L}), q_{T-t}(\mathrm{U}))$")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure_meeting_overlay.png"), dpi=160)
    plt.close(fig)

    # Panels
    fig, axes = plt.subplots(len(rep_defs), len(schedules), figsize=(14, 18), sharex=True)
    sched_names = ["cosine", "linear"]
    rep_names = list(rep_defs.keys())

    for i, rep_name in enumerate(rep_names):
        for j, sched_name in enumerate(sched_names):
            ax = axes[i, j]
            res = results[sched_name][rep_name]
            ax.plot(timesteps, res["mean_curve"], color=rep_colors[rep_name], linewidth=2.2)
            ax.fill_between(
                timesteps,
                res["mean_curve"] - res["std_curve"],
                res["mean_curve"] + res["std_curve"],
                color=rep_colors[rep_name],
                alpha=0.12
            )
            ax.axvline(res["t_star"], color="red", linestyle="--", linewidth=1.5)
            ax.axhline(res["raw_mmd"], color="grey", linestyle=":", linewidth=1.1)
            ax.set_title(
                f"{rep_name}\n{sched_name} | tL={res['t_star']} tU={res['t_u_star']} | raw={res['raw_mmd']:.4f} | min={res['mmd_star']:.4f}",
                fontsize=10
            )
            ax.set_ylabel(r"MMD$^2$")
            ax.grid(alpha=0.2)
            if i == len(rep_names) - 1:
                ax.set_xlabel("timestep for Pool L")

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure_meeting_panels.png"), dpi=160)
    plt.close(fig)

    # Noise support
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(N_CHANNELS)
    bw = 0.35

    axes[0].bar(x - bw/2, L_ww_std, bw, color="steelblue", alpha=0.85, label="Pool L")
    axes[0].bar(x + bw/2, U_ww_std, bw, color="darkorange", alpha=0.85, label="Pool U")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(KEY_CHANNELS)
    axes[0].set_xlabel("Channel")
    axes[0].set_ylabel("Mean within-window std")
    axes[0].set_title("Within-window signal fluctuation")
    axes[0].legend()

    bars = axes[1].bar(x, noise_ratio, color="darkorange", alpha=0.85)
    axes[1].axhline(1.0, color="grey", linestyle="--", linewidth=1.2)
    axes[1].axhline(
        noise_ratio_mean,
        color="red",
        linestyle=":",
        linewidth=1.5,
        label=f"mean ratio = {noise_ratio_mean:.2f}x"
    )
    for bar, val in zip(bars, noise_ratio):
        axes[1].text(
            bar.get_x() + bar.get_width()/2,
            val + 0.03,
            f"{val:.2f}x",
            ha="center",
            va="bottom",
            fontsize=9
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(KEY_CHANNELS)
    axes[1].set_xlabel("Channel")
    axes[1].set_ylabel("Pool U / Pool L within-window std")
    axes[1].set_title("Pool U is noisier than Pool L")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure_meeting_noise_support.png"), dpi=160)
    plt.close(fig)

    # Summary
    summary = []
    summary.append("MEETING-SPACE DDPM TEST")
    summary.append("=" * 76)
    summary.append(f"Pool L directory             : {POOL_L_DIR}")
    summary.append(f"Pool U directory             : {POOL_U_DIR}")
    summary.append(f"Output directory             : {OUTPUT_DIR}")
    summary.append("")
    summary.append(f"Window size W                : {W}")
    summary.append(f"Pool L windows               : {N_L}")
    summary.append(f"Pool U windows               : {N_U}")
    summary.append(f"Channels                     : {', '.join(KEY_CHANNELS)}")
    summary.append(f"Cosine schedule T            : {T_DIFFUSION}")
    summary.append(f"Linear beta range            : [{BETA_START}, {BETA_END}]")
    summary.append(f"MMD repeats per timestep     : {N_REPEATS}")
    summary.append("")
    summary.append(f"Pool U / Pool L noise ratio  : {noise_ratio_mean:.3f}x")
    for ci, ch in enumerate(KEY_CHANNELS):
        summary.append(
            f"  {ch}: L_ww_std={L_ww_std[ci]:.4f}  U_ww_std={U_ww_std[ci]:.4f}  ratio={noise_ratio[ci]:.3f}x"
        )
    summary.append("")
    summary.append("Per-schedule / per-representation results:")
    summary.append("-" * 76)

    for sched_name in sched_names:
        summary.append(f"[SCHEDULE: {sched_name}]")
        for rep_name in rep_names:
            res = results[sched_name][rep_name]
            summary.append(f"  [{rep_name}]")
            summary.append(f"    gamma                    : {res['gamma']:.6e}")
            summary.append(f"    raw MMD²(L,U)            : {res['raw_mmd']:.6f}")
            summary.append(f"    best t_L                 : {res['t_star']}")
            summary.append(f"    best t_U                 : {res['t_u_star']}")
            summary.append(f"    alpha_bar_L              : {res['alpha_star_L']:.6f}")
            summary.append(f"    alpha_bar_U              : {res['alpha_star_U']:.6f}")
            summary.append(f"    noise fraction L         : {1 - res['alpha_star_L']:.6f}")
            summary.append(f"    noise fraction U         : {1 - res['alpha_star_U']:.6f}")
            summary.append(f"    min MMD²                 : {res['mmd_star']:.6f}")
            summary.append(f"    interpretation           : {res['interpretation']}")
            summary.append("")
        summary.append("")

    summary.append("Files written:")
    summary.append("  - meeting_space_curve.csv")
    summary.append("  - meeting_space_summary.txt")
    summary.append("  - figure_meeting_overlay.png")
    summary.append("  - figure_meeting_panels.png")
    summary.append("  - figure_meeting_noise_support.png")

    with open(os.path.join(OUTPUT_DIR, "meeting_space_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + "\n")

    print("\n" + "=" * 76)
    print("MEETING-SPACE DDPM TEST COMPLETE")
    print("=" * 76)
    print("\n".join(summary))
    print()


if __name__ == "__main__":
    main()