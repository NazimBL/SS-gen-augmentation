"""
step0_analysis.py
=================
Domain gap quantification for a semi-supervised diffusion model applied to
wearable multiwavelength spectroscopy data.

Two data pools:
  Pool L — labeled, clean recordings (CSV Format A, XLSX Format B, CSV Format C)
  Pool U — unlabeled, messy recordings (CSV Format A only, variable length)

Key channels extracted (all formats → internal names):
  610 nm / ch9  → ch610
  705 nm / ch12 → ch705
  810 nm / ch15 → ch810
  940 nm / ch18 → ch940

Window size W is determined dynamically:
  W = min(min_rows_across_Pool_L_files, 98)
  Error if W < 60.
  Every Pool L file is resampled to exactly W rows (linspace-based index sampling).
  Pool U is tiled into non-overlapping W-sample windows.

Steps:
  0a — Per-channel statistics (mean, std, CV)
  0b — Variance gap (sigma2_domain, SNR_domain) + within-window noise ratio figure
  0c — MMD² on raw (N, W*4) flat vectors, RBF kernel, median heuristic
  0d — Asymmetric MMD² vs timestep: Pool L noised to t, Pool U noised to (T-t).
       Finds t_meeting = argmin MMD where both distributions meet in noisy space.
  0e — PCA biplot with channel loading arrows (primary) + t-SNE

All outputs written to 'outputs/'.
"""

# ── Auto-install openpyxl if absent ──────────────────────────────────────────
import subprocess, sys
try:
    import openpyxl          # noqa: F401
except ImportError:
    print("openpyxl not found — installing …")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "openpyxl"])
    print("openpyxl installed.\n")

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import cdist

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
POOL_L_DIR = "pool_L"
POOL_U_DIR = "pool_U"

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
MAX_W        = 98
MIN_W        = 60
OUTPUT_DIR   = "outputs"
T_DIFFUSION  = 1000
MMD_STEP     = 25
S_COSINE     = 0.008    # cosine schedule offset (Nichol & Dhariwal 2021)

# Format A / Pool U: channel col name → internal name
CSV_CHANNEL_MAP = {
    "ch9":  "ch610",
    "ch12": "ch705",
    "ch15": "ch810",
    "ch18": "ch940",
}

# Format B (XLSX) and Format C (CSV wavelength names): col → internal name
WL_COLUMN_MAP = {
    "610nm": "ch610",
    "705nm": "ch705",
    "810nm": "ch810",
    "940nm": "ch940",
}

KEY_CHANNELS = ["ch610", "ch705", "ch810", "ch940"]
N_CHANNELS   = len(KEY_CHANNELS)   # 4

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# FILE LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_pool_l_file(filepath):
    """
    Auto-detect format and load one Pool L file.

    Detection order:
      .xlsx                     → Format B  (wavelength column names)
      .csv, first col=timestamp → Format A  (channel numbers ch1…ch18)
      .csv, has "610nm" column  → Format C  (wavelength column names)
      else                      → skip with warning + column list

    Returns (DataFrame[ch610,ch705,ch810,ch940], format_label) or (None, None).
    """
    fname = os.path.basename(filepath)
    ext   = os.path.splitext(filepath)[1].lower()
    try:
        if ext == ".xlsx":
            df = pd.read_excel(filepath, engine="openpyxl")
            missing = [c for c in WL_COLUMN_MAP if c not in df.columns]
            if missing:
                warnings.warn(f"[Pool L] {fname}: Format B missing {missing} — skipping.")
                return None, None
            df  = df[list(WL_COLUMN_MAP.keys())].rename(columns=WL_COLUMN_MAP)
            fmt = "B"

        elif ext == ".csv":
            df = pd.read_csv(filepath)
            if df.empty:
                warnings.warn(f"[Pool L] {fname}: empty CSV — skipping.")
                return None, None
            first_col = df.columns[0].strip().lower()
            if first_col == "timestamp":
                missing = [c for c in CSV_CHANNEL_MAP if c not in df.columns]
                if missing:
                    warnings.warn(f"[Pool L] {fname}: Format A missing {missing} — skipping.")
                    return None, None
                df  = df[list(CSV_CHANNEL_MAP.keys())].rename(columns=CSV_CHANNEL_MAP)
                fmt = "A"
            elif "610nm" in df.columns:
                missing = [c for c in WL_COLUMN_MAP if c not in df.columns]
                if missing:
                    warnings.warn(f"[Pool L] {fname}: Format C missing {missing} — skipping.")
                    return None, None
                df  = df[list(WL_COLUMN_MAP.keys())].rename(columns=WL_COLUMN_MAP)
                fmt = "C"
            else:
                warnings.warn(
                    f"[Pool L] {fname}: unrecognized columns "
                    f"{list(df.columns[:6])} — skipping."
                )
                return None, None
        else:
            warnings.warn(f"[Pool L] {fname}: unsupported extension '{ext}' — skipping.")
            return None, None

        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        if df.empty:
            warnings.warn(f"[Pool L] {fname}: no numeric rows after cleaning — skipping.")
            return None, None
        return df, fmt

    except Exception as exc:
        warnings.warn(f"[Pool L] {fname}: read error — {exc} — skipping.")
        return None, None


def load_pool_u_file(filepath):
    """Load one Pool U CSV (Format A only). Returns DataFrame or None."""
    fname = os.path.basename(filepath)
    try:
        df = pd.read_csv(filepath)
        if df.empty or df.columns[0].strip().lower() != "timestamp":
            warnings.warn(f"[Pool U] {fname}: first column is not 'timestamp' — skipping.")
            return None
        missing = [c for c in CSV_CHANNEL_MAP if c not in df.columns]
        if missing:
            warnings.warn(f"[Pool U] {fname}: missing columns {missing} — skipping.")
            return None
        df = df[list(CSV_CHANNEL_MAP.keys())].rename(columns=CSV_CHANNEL_MAP)
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        if df.empty:
            warnings.warn(f"[Pool U] {fname}: no numeric rows after cleaning — skipping.")
            return None
        return df
    except Exception as exc:
        warnings.warn(f"[Pool U] {fname}: read error — {exc} — skipping.")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# WINDOWING
# ─────────────────────────────────────────────────────────────────────────────

def resample_to_W(arr, W):
    """
    Resample (n_rows, 4) array to exactly (W, 4) using uniform index sampling.
        indices = np.linspace(0, n-1, W).astype(int)
    Identity operation when n == W.
    """
    n = len(arr)
    if n == W:
        return arr.copy()
    indices = np.linspace(0, n - 1, W).astype(int)
    return arr[indices]


def tile_pool_u(df, W):
    """
    Tile Pool U DataFrame into non-overlapping W-sample windows.
    Remainder rows (< W) are discarded.
    Returns (N, W, 4) array or None if df is too short.
    """
    n = len(df)
    n_windows = n // W
    if n_windows == 0:
        return None
    arr = df[KEY_CHANNELS].values[: n_windows * W].astype(np.float64)
    return arr.reshape(n_windows, W, N_CHANNELS)


# ─────────────────────────────────────────────────────────────────────────────
# FLAT VECTOR HELPER  (channel-major layout)
#   Channel ci occupies positions [ci*W : (ci+1)*W] in the flat vector.
# ─────────────────────────────────────────────────────────────────────────────

def to_flat_chm(X):
    """(N, W, C) tensor → (N, W*C) channel-major flat matrix."""
    return X.transpose(0, 2, 1).reshape(len(X), -1).astype(np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# MMD UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def compute_gamma(X_all, max_samples=500):
    """
    RBF kernel bandwidth via median Euclidean distance heuristic:
        gamma = 1 / (2 * median_pairwise_dist²)
    """
    rng = np.random.default_rng(0)
    if len(X_all) > max_samples:
        idx   = rng.choice(len(X_all), max_samples, replace=False)
        X_sub = X_all[idx]
    else:
        X_sub = X_all
    dist_mat    = pairwise_distances(X_sub, metric="euclidean")
    median_dist = np.median(dist_mat[dist_mat > 0])
    return float(1.0 / (2.0 * median_dist ** 2)) if median_dist > 0 else 1.0


def compute_mmd_squared(X, Y, gamma):
    """
    Unbiased MMD² with RBF kernel  k(a,b) = exp(-gamma * ||a-b||²).
    X: (n, d),  Y: (m, d).
    """
    def rbf(A, B):
        return np.exp(-gamma * cdist(A, B, metric="sqeuclidean"))

    Kxx = rbf(X, X)
    Kyy = rbf(Y, Y)
    Kxy = rbf(X, Y)
    n, m = len(X), len(Y)
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)
    return float(
        Kxx.sum() / (n * (n - 1))
        + Kyy.sum() / (m * (m - 1))
        - 2.0 * Kxy.mean()
    )


# ─────────────────────────────────────────────────────────────────────────────
# COSINE NOISE SCHEDULE
# ─────────────────────────────────────────────────────────────────────────────

def build_alphas_bar(T, s=S_COSINE):
    """Precompute ᾱ_t for t=0…T using cosine schedule. Returns array (T+1,)."""
    t_arr = np.arange(T + 1, dtype=np.float64)
    f_t   = np.cos((t_arr / T + s) / (1.0 + s) * np.pi / 2.0) ** 2
    return f_t / f_t[0]


def forward_diffuse_tensor(X, alpha_bar):
    """
    X_t = sqrt(ᾱ_t)*X + sqrt(1-ᾱ_t)*ε,  ε ~ N(0, I).
    Returns noised tensor of same shape as X.
    """
    eps = np.random.randn(*X.shape)
    return np.sqrt(alpha_bar) * X + np.sqrt(1.0 - alpha_bar) * eps


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    np.random.seed(42)

    # ══════════════════════════════════════════════════════════
    # PHASE 1 — Load all Pool L files (raw, no windowing yet)
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("Loading Pool L files …")
    print("=" * 65)

    l_raw     = []   # list of (np.ndarray (n,4), fname_short, fmt)
    l_skipped = []

    supported_exts = (".csv", ".xlsx")
    for fname in sorted(os.listdir(POOL_L_DIR)):
        if os.path.splitext(fname)[1].lower() not in supported_exts:
            continue
        fpath   = os.path.join(POOL_L_DIR, fname)
        df, fmt = load_pool_l_file(fpath)
        if df is None:
            l_skipped.append(fname)
            continue
        arr = df[KEY_CHANNELS].values.astype(np.float64)
        l_raw.append((arr, fname, fmt))

    if not l_raw:
        raise RuntimeError(
            "No valid Pool L files found — check pool_L/ directory and file formats."
        )

    print("\nPool L file row counts:")
    for arr, fname, fmt in l_raw:
        print(f"  {fname:<55s}  Format {fmt}  →  {len(arr):4d} rows")

    if l_skipped:
        print(f"\nPool L skipped ({len(l_skipped)}): {l_skipped}")

    # ── Determine global window size W ────────────────────────────────────
    min_rows_val  = min(len(arr) for arr, _, _ in l_raw)
    min_rows_file = next(f for arr, f, _ in l_raw if len(arr) == min_rows_val)
    print(f"\nMinimum rows in Pool L: {min_rows_val}  (from file: {min_rows_file})")

    W = min(min_rows_val, MAX_W)
    if W < MIN_W:
        raise RuntimeError(
            f"Global window size W = {W} is below the minimum of {MIN_W}. "
            f"Check your Pool L files — something may be wrong."
        )
    print(f"Global window size W = {W} samples"
          + (f"  (capped from {min_rows_val} to {MAX_W})" if min_rows_val > MAX_W else ""))

    # ── Resample every Pool L file to exactly W rows ──────────────────────
    X_L_list = [resample_to_W(arr, W) for arr, _, _ in l_raw]
    X_L      = np.stack(X_L_list, axis=0)   # (N_L, W, 4)
    N_L      = len(X_L)

    # ══════════════════════════════════════════════════════════
    # PHASE 2 — Load Pool U and tile into W-sample windows
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("Loading Pool U files …")
    print("=" * 65)

    u_chunks      = []
    u_source_segs = []
    u_files_loaded = 0

    for fname in sorted(os.listdir(POOL_U_DIR)):
        if not fname.lower().endswith(".csv"):
            continue
        fpath = os.path.join(POOL_U_DIR, fname)
        df    = load_pool_u_file(fpath)
        if df is None:
            continue
        chunk = tile_pool_u(df, W)
        if chunk is not None and len(chunk) > 0:
            print(f"  {fname:<55s}  →  {len(chunk):3d} windows  ({len(df)} rows)")
            u_chunks.append(chunk)
            u_source_segs.extend([fname] * len(chunk))
            u_files_loaded += 1

    if not u_chunks:
        raise RuntimeError(
            "No valid Pool U files found — check pool_U/ directory and file formats."
        )

    X_U          = np.concatenate(u_chunks, axis=0)   # (N_U, W, 4)
    u_source_arr = np.array(u_source_segs)
    N_U          = len(X_U)

    # ══════════════════════════════════════════════════════════
    # DATA POOL SUMMARY
    # ══════════════════════════════════════════════════════════
    feat_dim = W * N_CHANNELS
    box_w    = 48

    def box_line(label, value, width=box_w):
        content = f"{label}: {value}"
        return f"  {content:<{width}}"

    print("\n")
    print("  " + "+" + "=" * box_w + "+")
    print("  |" + "FINAL DATA POOL SUMMARY".center(box_w) + "|")
    print("  |" + "-" * box_w + "|")
    print("  |" + box_line("Window size W", f"{W} samples") + "|")
    print("  |" + box_line("Pool L files loaded", f"{N_L}") + "|")
    print("  |" + box_line("Pool L windows total", f"{N_L}  (1 per file)") + "|")
    print("  |" + box_line("Pool U files loaded", f"{u_files_loaded}") + "|")
    print("  |" + box_line("Pool U windows total", f"{N_U}") + "|")
    print("  |" + box_line("Total windows", f"{N_L + N_U}") + "|")
    print("  |" + box_line("Flat feature dim", f"{feat_dim}  (W*4 = {W}*4)") + "|")
    print("  " + "+" + "=" * box_w + "+")
    print(f"\n  X_L shape : {X_L.shape}   (N_L, W, 4)")
    print(f"  X_U shape : {X_U.shape}   (N_U, W, 4)")

    # Raw flat matrices used throughout
    X_L_flat = to_flat_chm(X_L)   # (N_L, W*4)
    X_U_flat = to_flat_chm(X_U)   # (N_U, W*4)

    # ══════════════════════════════════════════════════════════
    # STEP 0a — Per-channel statistics (raw tensors)
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("STEP 0a — Per-channel statistics (mean, std, CV)")
    print("=" * 65)

    rows_0a = []
    for ci, ch in enumerate(KEY_CHANNELS):
        L_ch = X_L[:, :, ci]   # (N_L, W)
        U_ch = X_U[:, :, ci]   # (N_U, W)

        L_pw_mean = L_ch.mean(axis=1)
        L_pw_std  = L_ch.std(axis=1)
        L_pw_cv   = L_pw_std / (L_pw_mean + 1e-9)

        U_pw_mean = U_ch.mean(axis=1)
        U_pw_std  = U_ch.std(axis=1)
        U_pw_cv   = U_pw_std / (U_pw_mean + 1e-9)

        rows_0a.append({
            "channel":         ch,
            "L_mean_of_means": L_pw_mean.mean(),
            "L_mean_of_stds":  L_pw_std.mean(),
            "L_mean_CV":       L_pw_cv.mean(),
            "U_mean_of_means": U_pw_mean.mean(),
            "U_mean_of_stds":  U_pw_std.mean(),
            "U_mean_CV":       U_pw_cv.mean(),
        })

    stats_df = pd.DataFrame(rows_0a)
    print(stats_df.to_string(index=False, float_format="{:.5f}".format))

    csv_0a = os.path.join(OUTPUT_DIR, "step0a_stats.csv")
    stats_df.to_csv(csv_0a, index=False)
    print(f"\n  Saved → {csv_0a}")

    # Figure 1a
    fig, ax = plt.subplots(figsize=(10, 6))
    x     = np.arange(N_CHANNELS)
    width = 0.35
    ax.bar(x - width / 2, stats_df["L_mean_of_means"].values, width,
           yerr=stats_df["L_mean_of_stds"].values, label="Pool L (clean)",
           color="steelblue", capsize=5, alpha=0.85)
    ax.bar(x + width / 2, stats_df["U_mean_of_means"].values, width,
           yerr=stats_df["U_mean_of_stds"].values, label="Pool U (messy)",
           color="darkorange", capsize=5, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(KEY_CHANNELS)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Signal (mean ± std across windows)")
    ax.set_title(f"Step 0a — Per-channel Mean ± Std: Pool L vs Pool U  (W={W})")
    ax.legend()
    plt.tight_layout()
    path_fig1a = os.path.join(OUTPUT_DIR, "figure1a_channel_stats.png")
    fig.savefig(path_fig1a, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path_fig1a}")

    # ══════════════════════════════════════════════════════════
    # STEP 0b — Variance gap + within-window noise ratio
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("STEP 0b — Variance gap (sigma2_domain, SNR_domain per channel)")
    print("=" * 65)

    rows_0b = []
    for ci, ch in enumerate(KEY_CHANNELS):
        L_ch = X_L[:, :, ci]
        U_ch = X_U[:, :, ci]

        sigma2_clean  = float(L_ch.var(axis=1).mean())
        sigma2_messy  = float(U_ch.var(axis=1).mean())
        sigma2_domain = sigma2_messy - sigma2_clean
        snr_domain    = sigma2_clean / (sigma2_domain + 1e-12)
        t_star_var    = float(np.clip(
            sigma2_domain / (sigma2_domain + sigma2_clean + 1e-12), 0.0, 1.0
        ))

        rows_0b.append({
            "channel":             ch,
            "sigma2_clean":        sigma2_clean,
            "sigma2_messy":        sigma2_messy,
            "sigma2_domain":       sigma2_domain,
            "SNR_domain":          snr_domain,
            "t_star_variance_est": t_star_var,
        })
        snr_note = "signal dominates" if snr_domain >= 1.0 else "gap dominates!"
        print(
            f"  {ch}  sigma2_clean={sigma2_clean:10.4f}  "
            f"sigma2_messy={sigma2_messy:10.4f}  "
            f"sigma2_domain={sigma2_domain:10.4f}  "
            f"SNR_domain={snr_domain:.3f}  ({snr_note})  "
            f"t*_var={t_star_var:.4f}"
        )

    var_df = pd.DataFrame(rows_0b)
    csv_0b = os.path.join(OUTPUT_DIR, "step0b_variance_gap.csv")
    var_df.to_csv(csv_0b, index=False)
    print(f"\n  Saved → {csv_0b}")

    # Figure 1b — variance gap bar chart
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()
    x   = np.arange(N_CHANNELS)
    ax1.bar(x, var_df["sigma2_domain"].values,
            color="steelblue", alpha=0.8, label="sigma2_domain")
    ax2.plot(x, var_df["t_star_variance_est"].values,
             "ro--", linewidth=2, markersize=8, label="t* var est (0–1)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(KEY_CHANNELS)
    ax1.set_xlabel("Channel")
    ax1.set_ylabel("sigma2_domain  (messy − clean variance)", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")
    ax2.set_ylabel("t* variance estimate (proportion 0–1)", color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.set_ylim(0, 1.05)
    ax1.set_title("Step 0b — Variance Gap per Channel")
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, loc="upper right")
    plt.tight_layout()
    path_fig1b = os.path.join(OUTPUT_DIR, "figure1b_variance_gap.png")
    fig.savefig(path_fig1b, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path_fig1b}")

    # ── Within-window noise ratio ─────────────────────────────────────────────
    # Per-channel: mean of per-window std across all windows.
    # This captures how much signal fluctuates within a single window,
    # i.e. the intrinsic noise level already present in each pool.
    print("\n" + "-" * 65)
    print("STEP 0b (noise ratio) — Within-window std: Pool L vs Pool U")
    print("-" * 65)

    L_ww_std = np.array([X_L[:, :, ci].std(axis=1).mean() for ci in range(N_CHANNELS)])
    U_ww_std = np.array([X_U[:, :, ci].std(axis=1).mean() for ci in range(N_CHANNELS)])
    noise_ratio = U_ww_std / (L_ww_std + 1e-12)   # > 1 means Pool U is noisier

    print(f"\n  {'Channel':<8s}  {'L ww-std':>12s}  {'U ww-std':>12s}  {'U/L ratio':>10s}")
    print(f"  {'-'*8}  {'-'*12}  {'-'*12}  {'-'*10}")
    for ci, ch in enumerate(KEY_CHANNELS):
        print(f"  {ch:<8s}  {L_ww_std[ci]:12.4f}  {U_ww_std[ci]:12.4f}  "
              f"{noise_ratio[ci]:10.3f}x")

    X_factor  = float(noise_ratio.mean())   # average "Pool U is X times noisier"
    # ratio = L_std / U_std (< 1 when U is noisier).
    # Pool L needs T*(1-ratio) forward steps to reach Pool U's noise level.
    # Pool U needs T*ratio   forward steps to reach Pool U's noise level from above.
    ratio     = 1.0 / X_factor
    steps_L   = T_DIFFUSION * (1.0 - ratio)   # additional noise needed for Pool L
    steps_U   = T_DIFFUSION * ratio            # additional noise needed for Pool U
    t_meeting_noise = int(round(steps_L))

    print(f"\n  Pool U is already {X_factor:.2f}x noisier than Pool L on average.")
    print(f"  Pool U needs approximately T*(1 - ratio) = "
          f"T*(1 - 1/{X_factor:.2f}) ≈ {steps_U:.0f} additional diffusion steps "
          f"to reach xT,")
    print(f"  while Pool L needs T*ratio = T*(1/{X_factor:.2f}) ≈ "
          f"{steps_L:.0f} steps.")
    print(f"  → Expected meeting point: t ≈ {t_meeting_noise}  "
          f"(Pool L noised to t, Pool U noised to T-t)")

    # Figure 0b_noise — within-window std comparison + ratio
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    bw = 0.35
    xp = np.arange(N_CHANNELS)
    ax.bar(xp - bw / 2, L_ww_std, bw, color="steelblue", alpha=0.85,
           label="Pool L (clean)")
    ax.bar(xp + bw / 2, U_ww_std, bw, color="darkorange", alpha=0.85,
           label="Pool U (messy)")
    ax.set_xticks(xp)
    ax.set_xticklabels(KEY_CHANNELS)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Mean within-window std")
    ax.set_title("Within-window Signal Noise: Pool L vs Pool U")
    ax.legend()

    ax = axes[1]
    bars = ax.bar(xp, noise_ratio, color=[
        "steelblue" if r <= 1.0 else "darkorange" for r in noise_ratio
    ], alpha=0.85)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1.2,
               label="ratio = 1  (equal noise)")
    ax.axhline(X_factor, color="red", linestyle=":", linewidth=1.5,
               label=f"mean ratio = {X_factor:.2f}x")
    for bar, val in zip(bars, noise_ratio):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.2f}x", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xp)
    ax.set_xticklabels(KEY_CHANNELS)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Pool U ww-std  /  Pool L ww-std")
    ax.set_title("Pool U / Pool L Within-window Noise Ratio")
    ax.legend(fontsize=8)

    fig.suptitle(
        f"Step 0b — Within-window Noise Analysis\n"
        f"Pool U is {X_factor:.2f}x noisier than Pool L on average  "
        f"→  expected meeting point at t ≈ {t_meeting_noise}",
        fontsize=10,
    )
    plt.tight_layout()
    path_fig0b_noise = os.path.join(OUTPUT_DIR, "figure0b_noise_ratio.png")
    fig.savefig(path_fig0b_noise, dpi=150)
    plt.close(fig)
    print(f"\n  Saved → {path_fig0b_noise}")

    # ══════════════════════════════════════════════════════════
    # STEP 0c — MMD² on raw flat tensors
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("STEP 0c — MMD² on raw flat tensors")
    print("=" * 65)
    print(f"  X_L_flat {X_L_flat.shape},  X_U_flat {X_U_flat.shape},  "
          f"feat_dim = {feat_dim}")
    print(f"  Computing gamma via median pairwise Euclidean distance …")

    all_flat = np.vstack([X_L_flat, X_U_flat])
    gamma    = compute_gamma(all_flat, max_samples=500)
    print(f"  gamma = {gamma:.4e}")

    mmd2_value = compute_mmd_squared(X_L_flat, X_U_flat, gamma)
    print(f"  MMD² (raw, RBF kernel) = {mmd2_value:.6f}")
    print(f"  Feature dimension      = {feat_dim}  (W*4 = {W}*4)")

    txt_0c = os.path.join(OUTPUT_DIR, "step0c_mmd.txt")
    with open(txt_0c, "w", encoding="utf-8") as fh:
        fh.write("MMD2 between Pool L and Pool U  (raw flat tensors)\n")
        fh.write("=" * 50 + "\n")
        fh.write(f"MMD2 (raw, RBF kernel)  = {mmd2_value:.6f}\n")
        fh.write(f"Preprocessing           : none\n")
        fh.write(f"Feature dimension       = {feat_dim}  (W*4, W={W})\n")
        fh.write(f"gamma                   = {gamma:.4e}\n")
        fh.write(f"Kernel                  : RBF Gaussian\n")
        fh.write(f"Bandwidth method        : median pairwise Euclidean dist\n")
        fh.write(f"Pool L windows          = {N_L}\n")
        fh.write(f"Pool U windows          = {N_U}\n")
    print(f"\n  Saved → {txt_0c}")

    # ══════════════════════════════════════════════════════════
    # STEP 0d — Asymmetric MMD² vs diffusion timestep
    #
    # Pool U is already noisier than Pool L.  Instead of noising
    # only Pool L toward Pool U, we noise BOTH symmetrically toward
    # a shared noisy space:
    #   X_L_t   = forward_diffuse(X_L, alpha_bar[t])      ← add noise
    #   X_U_t   = forward_diffuse(X_U, alpha_bar[T - t])  ← add noise
    #
    # At t=0:   X_L untouched,   X_U fully noised  (alpha_bar[T] ≈ 0)
    # At t=T:   X_L fully noised, X_U untouched
    # At t=t*:  MMD is minimised — the distributions meet in noisy space.
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("STEP 0d — Asymmetric MMD² vs diffusion timestep")
    print("  Pool L noised to t,  Pool U noised to (T-t)")
    print("=" * 65)

    alphas_bar = build_alphas_bar(T_DIFFUSION, s=S_COSINE)
    timesteps  = list(range(0, T_DIFFUSION + 1, MMD_STEP))
    mmd2_curve = []

    print(f"  Noise schedule: cosine (s={S_COSINE}),  T={T_DIFFUSION}")
    print(f"  Evaluating MMD² at {len(timesteps)} timesteps  (step={MMD_STEP})")
    print(f"  gamma fixed from Step 0c  (gamma={gamma:.4e})")

    for t in timesteps:
        a_t_L   = alphas_bar[t]
        a_t_U   = alphas_bar[T_DIFFUSION - t]
        X_L_t   = forward_diffuse_tensor(X_L, a_t_L)          # (N_L, W, 4)
        X_U_t   = forward_diffuse_tensor(X_U, a_t_U)          # (N_U, W, 4)
        mmd2_t  = compute_mmd_squared(to_flat_chm(X_L_t),
                                      to_flat_chm(X_U_t), gamma)
        mmd2_curve.append(mmd2_t)
        if t % 200 == 0:
            print(f"    t={t:4d}  αL={a_t_L:.4f}  αU={a_t_U:.4f}  MMD²={mmd2_t:.6f}")

    mmd2_curve   = np.array(mmd2_curve)
    t_star_idx   = int(np.argmin(mmd2_curve))
    t_meeting    = timesteps[t_star_idx]
    ab_L_meeting = alphas_bar[t_meeting]
    ab_U_meeting = alphas_bar[T_DIFFUSION - t_meeting]

    print(f"\n  t_meeting (MMD minimum) = timestep {t_meeting}")
    print(f"    Pool L  alpha_bar = {ab_L_meeting:.4f}  "
          f"(noise fraction added = {1 - ab_L_meeting:.4f})")
    print(f"    Pool U  alpha_bar = {ab_U_meeting:.4f}  "
          f"(noise fraction added = {1 - ab_U_meeting:.4f})")
    print(f"    MMD² at meeting   = {mmd2_curve[t_star_idx]:.6f}")
    print(f"  Noise-ratio estimate: t_meeting ≈ {t_meeting_noise}  "
          f"(from within-window std ratio),  "
          f"MMD meeting = {t_meeting}")

    rel_diff  = abs(t_meeting - t_meeting_noise) / T_DIFFUSION
    agreement = "YES" if rel_diff <= 0.15 else "NO"
    print(f"  Agreement within 15% of T: {agreement}  "
          f"(|delta_t|/T = {rel_diff:.3f})")

    # Figure 1d — asymmetric MMD curve
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(timesteps, mmd2_curve, color="steelblue", linewidth=2,
            label="MMD²  [Pool L → t,  Pool U → T−t]")
    ax.axvline(x=t_meeting, color="red", linestyle="--", linewidth=1.8,
               label=f"t_meeting = {t_meeting}  (MMD minimum)")
    ax.axvline(x=t_meeting_noise, color="green", linestyle="--", linewidth=1.8,
               label=f"noise-ratio estimate ≈ {t_meeting_noise}")
    ax.axvline(x=T_DIFFUSION // 2, color="grey", linestyle=":", linewidth=1.2,
               alpha=0.7, label=f"T/2 = {T_DIFFUSION // 2}  (symmetric midpoint)")

    ax.set_xlabel("t  (Pool L noise level)           ←  T−t  (Pool U noise level)  →")
    ax.set_ylabel("MMD²")
    ax.set_title(
        f"Step 0d — Asymmetric Diffusion Meeting Point\n"
        f"Pool L noised to t  ∥  Pool U noised to T−t  |  t_meeting = {t_meeting}",
    )
    ax.legend(loc="upper right", fontsize=9)

    annot = (
        f"t_meeting (MMD)    = {t_meeting}\n"
        f"t_meeting (ratio)  = {t_meeting_noise}\n"
        f"Pool U is {X_factor:.2f}× noisier\n"
        f"Agreement ≤15%     = {agreement}"
    )
    ax.text(
        0.02, 0.97, annot,
        transform=ax.transAxes, fontsize=9,
        verticalalignment="top", horizontalalignment="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                  edgecolor="grey", alpha=0.9),
    )
    plt.tight_layout()
    path_fig1d = os.path.join(OUTPUT_DIR, "figure1d_mmd_vs_timestep.png")
    fig.savefig(path_fig1d, dpi=150)
    plt.close(fig)
    print(f"\n  Saved → {path_fig1d}")

    # ══════════════════════════════════════════════════════════
    # STEP 0e — PCA biplot (primary) + t-SNE
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("STEP 0e — PCA biplot (primary) + t-SNE")
    print("=" * 65)

    pca_data   = np.vstack([X_L_flat, X_U_flat])
    pca_labels = np.array(["Pool L"] * N_L + ["Pool U"] * N_U)

    print(f"  Running PCA on {len(pca_data)} windows × {feat_dim} dims …")
    pca    = PCA(n_components=2, random_state=42)
    scores = pca.fit_transform(pca_data)
    ev     = pca.explained_variance_ratio_ * 100
    print(f"  PC1 = {ev[0]:.1f}%,  PC2 = {ev[1]:.1f}%  "
          f"(cumulative {ev[0]+ev[1]:.1f}%)")

    # Channel loading arrows: ci occupies [ci*W : (ci+1)*W]
    channel_loads = np.array([
        [pca.components_[0, ci * W : (ci + 1) * W].mean(),
         pca.components_[1, ci * W : (ci + 1) * W].mean()]
        for ci in range(N_CHANNELS)
    ])   # (4, 2)

    print("  Channel mean loadings on PC1 / PC2:")
    for ci, ch in enumerate(KEY_CHANNELS):
        print(f"    {ch}  PC1={channel_loads[ci,0]:+.5f}  PC2={channel_loads[ci,1]:+.5f}")

    arrow_radius = 0.35 * max(np.abs(scores[:, 0]).max(), np.abs(scores[:, 1]).max())
    load_mags    = np.sqrt((channel_loads ** 2).sum(axis=1))
    max_mag      = load_mags.max() + 1e-12
    ch_arrows    = channel_loads / max_mag * arrow_radius

    mask_L = pca_labels == "Pool L"
    mask_U = pca_labels == "Pool U"

    arrow_colors = ["#1a7a1a", "#8b0000", "#7b2f8b", "#b8610a"]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(scores[mask_L, 0], scores[mask_L, 1],
               color="steelblue", marker="o", alpha=0.6, s=60,
               label=f"Pool L (clean, n={N_L})", zorder=2)
    ax.scatter(scores[mask_U, 0], scores[mask_U, 1],
               color="darkorange", marker=".", alpha=0.5, s=40,
               label=f"Pool U (messy, n={N_U})", zorder=2)

    for ci, ch in enumerate(KEY_CHANNELS):
        sx, sy = ch_arrows[ci]
        ax.annotate("", xy=(sx, sy), xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=arrow_colors[ci],
                                   lw=2.0, mutation_scale=14),
                    zorder=4)
        ax.text(sx * 1.18, sy * 1.18, ch,
                color=arrow_colors[ci], fontsize=9, fontweight="bold",
                ha="center", va="center", zorder=5)

    ax.axhline(0, color="grey", lw=0.5, linestyle="--", alpha=0.5)
    ax.axvline(0, color="grey", lw=0.5, linestyle="--", alpha=0.5)
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% variance)")
    ax.set_title(f"PCA: Pool L vs Pool U Domain Gap  (W={W}, raw)")
    ax.legend(loc="upper right")

    ev_text = (
        f"Cumulative variance (PC1+PC2): {ev[0]+ev[1]:.1f}%\n"
        "PC1 loads: "
        + "  ".join(f"{KEY_CHANNELS[ci]}={channel_loads[ci,0]:+.4f}" for ci in range(4))
        + "\nPC2 loads: "
        + "  ".join(f"{KEY_CHANNELS[ci]}={channel_loads[ci,1]:+.4f}" for ci in range(4))
    )
    ax.text(0.01, 0.01, ev_text, transform=ax.transAxes, fontsize=7, va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75))
    plt.tight_layout()
    path_fig1c_pca = os.path.join(OUTPUT_DIR, "figure1c_pca.png")
    fig.savefig(path_fig1c_pca, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path_fig1c_pca}")

    # Pool U outlier detection on PC1
    scores_U_pc1  = scores[mask_U, 0]
    mu_pc1        = scores_U_pc1.mean()
    sd_pc1        = scores_U_pc1.std()
    outlier_mask  = np.abs(scores_U_pc1 - mu_pc1) > 3.0 * sd_pc1
    outlier_u_idx = np.where(outlier_mask)[0]

    print(f"\n  Pool U PC1 outliers (|PC1 - mean| > 3*std):")
    print(f"    PC1 mean={mu_pc1:.3f},  std={sd_pc1:.3f},  "
          f"threshold=+/-{3*sd_pc1:.3f}")
    if len(outlier_u_idx) == 0:
        print("    None found.")
    else:
        for idx in outlier_u_idx:
            print(f"    Window {idx:4d}  (file: {u_source_arr[idx]:<50s})  "
                  f"PC1 = {scores_U_pc1[idx]:.3f}")

    # t-SNE on 8-dim [mean, std] × 4 channels
    def extract_features(X):
        N, _, C = X.shape
        f = np.zeros((N, 2 * C))
        for ci in range(C):
            f[:, ci * 2]     = X[:, :, ci].mean(axis=1)
            f[:, ci * 2 + 1] = X[:, :, ci].std(axis=1)
        return f

    L_feat = extract_features(X_L)
    U_feat = extract_features(X_U)

    MAX_TSNE = 500
    rng2     = np.random.default_rng(7)
    n_L_t    = min(MAX_TSNE // 2, N_L)
    n_U_t    = min(MAX_TSNE // 2, N_U)
    L_tx     = L_feat[rng2.choice(N_L, n_L_t, replace=False)]
    U_tx     = U_feat[rng2.choice(N_U, n_U_t, replace=False)]
    comb_t   = np.vstack([L_tx, U_tx])
    lbl_t    = np.array(["Pool L"] * n_L_t + ["Pool U"] * n_U_t)

    print(f"\n  Running t-SNE on {len(comb_t)} windows  "
          f"(Pool L={n_L_t}, Pool U={n_U_t}, 8-dim [mean,std]×4ch) …")
    perp = min(30, len(comb_t) - 1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perp)
    emb  = tsne.fit_transform(comb_t)

    fig, ax = plt.subplots(figsize=(10, 6))
    mL = lbl_t == "Pool L"
    mU = lbl_t == "Pool U"
    ax.scatter(emb[mL, 0], emb[mL, 1], color="steelblue",
               marker="o", alpha=0.6, s=40, label=f"Pool L (n={n_L_t})")
    ax.scatter(emb[mU, 0], emb[mU, 1], color="darkorange",
               marker=".", alpha=0.5, s=40, label=f"Pool U (n={n_U_t})")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.set_title("Domain Gap: Pool L vs Pool U  (8-dim [mean,std]×4ch features)")
    ax.legend()
    plt.tight_layout()
    path_fig1c_tsne = os.path.join(OUTPUT_DIR, "figure1c_tsne.png")
    fig.savefig(path_fig1c_tsne, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path_fig1c_tsne}")

    # ══════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    largest_gap_row = var_df.loc[var_df["sigma2_domain"].idxmax()]
    largest_gap_ch  = largest_gap_row["channel"]

    W52 = 56
    def brow(left, right, width=W52):
        content = f"  {left:<34s}: {right}"
        return f"  ||{content:<{width}}||"

    sep  = "  |+" + "-" * W52 + "+|"
    top  = "  |+" + "=" * W52 + "+|"
    hdr  = "  ||" + "STEP 0 COMPLETE SUMMARY".center(W52) + "||"

    summary_lines = [
        top, hdr, sep,
        brow("Window size W", f"{W} samples"),
        brow("Pool L windows", str(N_L)),
        brow("Pool U windows", str(N_U)),
        brow("Total windows", str(N_L + N_U)),
        brow("Flat feature dim", f"{feat_dim}  (W*4)"),
        sep,
        brow("MMD² (raw tensors)", f"{mmd2_value:.6f}"),
        brow("gamma (RBF kernel)", f"{gamma:.4e}"),
        sep,
        "  ||" + "  Variance gap per channel:".ljust(W52) + "||",
    ]
    for _, row in var_df.iterrows():
        ch_line = (
            f"  {row['channel']}: "
            f"sigma2_domain={row['sigma2_domain']:.4f}   "
            f"SNR={row['SNR_domain']:.3f}"
        )
        summary_lines.append("  ||" + ch_line.ljust(W52) + "||")
    summary_lines += [
        sep,
        "  ||" + "  Within-window noise ratio (U/L):".ljust(W52) + "||",
    ]
    for ci, ch in enumerate(KEY_CHANNELS):
        r_line = (f"  {ch}: L_ww_std={L_ww_std[ci]:.4f}  "
                  f"U_ww_std={U_ww_std[ci]:.4f}  ratio={noise_ratio[ci]:.3f}x")
        summary_lines.append("  ||" + r_line.ljust(W52) + "||")
    summary_lines += [
        sep,
        brow("Pool U noisier by factor", f"{X_factor:.2f}x  (mean U/L ww-std)"),
        brow("Noise-ratio meeting est.", f"t ≈ {t_meeting_noise}"),
        sep,
        brow("t_meeting (asymm. MMD)", f"timestep {t_meeting}"),
        brow("  Pool L alpha_bar at t*", f"{ab_L_meeting:.4f}"),
        brow("  Pool U alpha_bar at T-t*", f"{ab_U_meeting:.4f}"),
        brow("MMD² at meeting point", f"{mmd2_curve[t_star_idx]:.6f}"),
        brow("Noise ratio agrees (15%)", agreement),
        brow("Channel with largest gap", largest_gap_ch),
        sep,
        "  ||" + "  Output files:".ljust(W52) + "||",
        "  ||" + "    step0a_stats.csv".ljust(W52) + "||",
        "  ||" + "    step0b_variance_gap.csv".ljust(W52) + "||",
        "  ||" + "    step0c_mmd.txt".ljust(W52) + "||",
        "  ||" + "    figure1a_channel_stats.png".ljust(W52) + "||",
        "  ||" + "    figure1b_variance_gap.png".ljust(W52) + "||",
        "  ||" + "    figure0b_noise_ratio.png".ljust(W52) + "||",
        "  ||" + "    figure1c_pca.png".ljust(W52) + "||",
        "  ||" + "    figure1c_tsne.png".ljust(W52) + "||",
        "  ||" + "    figure1d_mmd_vs_timestep.png".ljust(W52) + "||",
        "  ||" + "    step0_summary.txt".ljust(W52) + "||",
        top,
    ]

    for line in summary_lines:
        print(line)

    summary_path = os.path.join(OUTPUT_DIR, "step0_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(summary_lines) + "\n")
    print(f"\n  Summary saved → {summary_path}")
    print("\nAll steps complete.\n")


if __name__ == "__main__":
    main()
