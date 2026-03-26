"""
step1_train_eval.py
===================
Semi-supervised 1D diffusion model for wearable NIR spectroscopy.

Step 1 — Train:    cosine-schedule DDPM, asymmetric Pool L / Pool U noise levels,
                   classifier-free guidance with FiLM-conditioned 1D UNet.
Step 2 — Infer:    DDIM reverse from T_U_MAX=575 for each Pool U window,
                   generating synthetic labeled samples for class 0 and 1.
Step 3 — Evaluate: MMD² validation, visual inspection, feature-space PCA.
"""

# ─── auto-install ──────────────────────────────────────────────────────────────
import subprocess, sys

def _ensure(pkg, import_name=None):
    try:
        __import__(import_name or pkg)
    except ImportError:
        print(f"  Installing {pkg} …")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

_ensure("openpyxl")
_ensure("torch")
_ensure("scikit-learn", "sklearn")

# ─── stdlib / third-party ──────────────────────────────────────────────────────
import os, math, warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.decomposition import PCA

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
POOL_L_DIR  = "pool_L"
POOL_U_DIR  = "pool_U"
OUTPUT_DIR  = "outputs_step1"
LABELS_CSV  = "labels.csv"

T           = 1000
T_L_MAX     = 425
T_U_MAX     = 575
S_COSINE    = 0.008

BATCH_SIZE  = 16
N_EPOCHS    = 1000
LR          = 1e-4
CFG_DROPOUT = 0.15
LABELED_FRAC = 0.4
GUIDANCE_W  = 1.5
DDIM_STEPS  = 50
SEED        = 42

W           = 80
N_CH        = 4

CSV_CHANNEL_MAP = {"ch9": "ch610", "ch12": "ch705",
                   "ch15": "ch810", "ch18": "ch940"}
WL_COLUMN_MAP   = {"610nm": "ch610", "705nm": "ch705",
                   "810nm": "ch810", "940nm": "ch940"}
KEY_CHANNELS    = ["ch610", "ch705", "ch810", "ch940"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def _read_pool_l_file(filepath):
    fname = os.path.basename(filepath)
    ext   = os.path.splitext(filepath)[1].lower()
    try:
        if ext == ".xlsx":
            df = pd.read_excel(filepath, engine="openpyxl")
            miss = [c for c in WL_COLUMN_MAP if c not in df.columns]
            if miss:
                warnings.warn(f"[Pool L] {fname}: missing {miss} — skip")
                return None
            df = df[list(WL_COLUMN_MAP)].rename(columns=WL_COLUMN_MAP)

        elif ext == ".csv":
            df = pd.read_csv(filepath)
            if df.empty:
                return None
            first = df.columns[0].strip().lower()
            if first == "timestamp":
                miss = [c for c in CSV_CHANNEL_MAP if c not in df.columns]
                if miss:
                    warnings.warn(f"[Pool L] {fname}: missing {miss} — skip")
                    return None
                df = df[list(CSV_CHANNEL_MAP)].rename(columns=CSV_CHANNEL_MAP)
            elif "610nm" in df.columns:
                miss = [c for c in WL_COLUMN_MAP if c not in df.columns]
                if miss:
                    warnings.warn(f"[Pool L] {fname}: missing {miss} — skip")
                    return None
                df = df[list(WL_COLUMN_MAP)].rename(columns=WL_COLUMN_MAP)
            else:
                warnings.warn(f"[Pool L] {fname}: unrecognised columns — skip")
                return None
        else:
            return None

        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        if df.empty:
            return None
        return df[KEY_CHANNELS].copy()
    except Exception as e:
        warnings.warn(f"[Pool L] {fname}: {e} — skip")
        return None


def _read_pool_u_file(filepath):
    fname = os.path.basename(filepath)
    try:
        df = pd.read_csv(filepath)
        if df.empty or df.columns[0].strip().lower() != "timestamp":
            warnings.warn(f"[Pool U] {fname}: invalid format — skip")
            return None
        miss = [c for c in CSV_CHANNEL_MAP if c not in df.columns]
        if miss:
            warnings.warn(f"[Pool U] {fname}: missing {miss} — skip")
            return None
        df = df[list(CSV_CHANNEL_MAP)].rename(columns=CSV_CHANNEL_MAP)
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        if df.empty:
            return None
        return df[KEY_CHANNELS].copy()
    except Exception as e:
        warnings.warn(f"[Pool U] {fname}: {e} — skip")
        return None


def _resample_to_W(arr, w):
    n = len(arr)
    if n == w:
        return arr.copy()
    idx = np.linspace(0, n - 1, w).astype(int)
    return arr[idx]


def _tile_pool_u(df, w):
    n   = len(df)
    ntiles = n // w
    if ntiles == 0:
        return None
    arr = df.values[: ntiles * w].astype(np.float64)
    return arr.reshape(ntiles, w, N_CH)


def load_all_data():
    print("\n" + "=" * 65)
    print("DATA LOADING")
    print("=" * 65)

    # ── labels ───────────────────────────────────────────────────────────────
    lbl_df = pd.read_csv(LABELS_CSV)
    lbl_df.columns = lbl_df.columns.str.strip()
    # normalise: strip whitespace, lowercase extension for matching
    lbl_df["filename"] = lbl_df["filename"].astype(str).str.strip()
    lbl_map = dict(zip(lbl_df["filename"], lbl_df["class_label"].astype(int)))

    # ── Pool L ───────────────────────────────────────────────────────────────
    l_windows, l_labels, l_names = [], [], []
    for fname in sorted(os.listdir(POOL_L_DIR)):
        if os.path.splitext(fname)[1].lower() not in (".csv", ".xlsx"):
            continue
        stem = os.path.splitext(fname)[0]
        # Use explicit key lookup — lbl_map.get() or-chaining is WRONG
        # because class label 0 is falsy and would always fall through.
        if fname in lbl_map:
            label = lbl_map[fname]
        elif stem in lbl_map:
            label = lbl_map[stem]
        else:
            warnings.warn(f"[Pool L] {fname}: not in labels.csv — skip")
            continue
        df = _read_pool_l_file(os.path.join(POOL_L_DIR, fname))
        if df is None:
            continue
        arr = _resample_to_W(df.values.astype(np.float64), W)   # (W, 4)
        l_windows.append(arr)
        l_labels.append(label)
        l_names.append(fname)

    if not l_windows:
        raise RuntimeError("No valid Pool L files found.")

    X_L = np.stack(l_windows, axis=0).astype(np.float64)   # (N_L, W, 4)
    Y_L = np.array(l_labels, dtype=int)

    n_stable   = int((Y_L == 0).sum())
    n_changing = int((Y_L == 1).sum())
    print(f"  Pool L: {len(X_L)} windows | {n_stable} Stable / {n_changing} Changing")

    # ── Pool U ───────────────────────────────────────────────────────────────
    u_chunks = []
    for fname in sorted(os.listdir(POOL_U_DIR)):
        if not fname.lower().endswith(".csv"):
            continue
        df = _read_pool_u_file(os.path.join(POOL_U_DIR, fname))
        if df is None:
            continue
        chunk = _tile_pool_u(df, W)
        if chunk is not None and len(chunk) > 0:
            u_chunks.append(chunk)

    if not u_chunks:
        raise RuntimeError("No valid Pool U files found.")

    X_U = np.concatenate(u_chunks, axis=0).astype(np.float64)  # (N_U, W, 4)
    print(f"  Pool U: {len(X_U)} windows (no labels)")

    return X_L, Y_L, X_U, l_names


# ══════════════════════════════════════════════════════════════════════════════
# NORMALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def get_normalization_stats(X_L):
    stats_path = os.path.join(OUTPUT_DIR, "normalization_stats.npz")
    if os.path.isfile(stats_path):
        s = np.load(stats_path)
        mu, sigma = s["mu"], s["sigma"]
        print(f"  Loaded stats from {stats_path}")
        for i, ch in enumerate(KEY_CHANNELS):
            print(f"    {ch}: mu={mu[i]:.4f}  sigma={sigma[i]:.4f}")
        return mu.astype(np.float64), sigma.astype(np.float64)

    flat  = X_L.reshape(-1, N_CH)
    mu    = flat.mean(axis=0)
    sigma = flat.std(axis=0) + 1e-8
    np.savez(stats_path, mu=mu, sigma=sigma,
             channel_names=np.array(KEY_CHANNELS))
    for i, ch in enumerate(KEY_CHANNELS):
        print(f"    {ch}: mu={mu[i]:.4f}  sigma={sigma[i]:.4f}")
    return mu.astype(np.float64), sigma.astype(np.float64)


def normalize(X, mu, sigma):
    return ((X - mu[None, None, :]) / sigma[None, None, :]).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# NOISE SCHEDULE
# ══════════════════════════════════════════════════════════════════════════════

def build_alphas_bar(total_t=T, s=S_COSINE):
    t_arr = np.arange(total_t + 1, dtype=np.float64)
    f = np.cos((t_arr / total_t + s) / (1.0 + s) * math.pi / 2.0) ** 2
    return (f / f[0]).astype(np.float32)


def forward_diffuse(x_batch, t_batch, alphas_bar):
    """
    x_batch : (B, 4, 80) float32 tensor on device
    t_batch : (B,) long tensor
    Returns  : x_t (B,4,80), eps (B,4,80)  — both on same device
    """
    a   = alphas_bar[t_batch.cpu().numpy()].astype(np.float32)   # (B,)
    a_t = torch.tensor(a, dtype=torch.float32,
                       device=x_batch.device)[:, None, None]      # (B,1,1)
    eps = torch.randn_like(x_batch)
    x_t = torch.sqrt(a_t) * x_batch + torch.sqrt(1.0 - a_t) * eps
    return x_t, eps


# ══════════════════════════════════════════════════════════════════════════════
# 1D UNET ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

def _sinusoidal_embedding(timesteps, dim):
    """timesteps: (B,) long → (B, dim)"""
    half  = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, dtype=torch.float32,
                                        device=timesteps.device) / half)
    args  = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)  # (B, half)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)  # (B, dim)


class _FiLM(nn.Module):
    def __init__(self, channels, cond_dim):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * channels)

    def forward(self, h, cond):
        gam, bet = self.proj(cond).chunk(2, dim=1)
        return gam.unsqueeze(-1) * h + bet.unsqueeze(-1)


class _EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride, cond_dim):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3,
                              padding=1, stride=stride)
        self.norm = nn.GroupNorm(8, out_ch)
        self.act  = nn.SiLU()
        self.film = _FiLM(out_ch, cond_dim)

    def forward(self, x, cond):
        h = self.act(self.norm(self.conv(x)))
        return self.film(h, cond)


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, skip_ch, cond_dim):
        super().__init__()
        self.up   = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4,
                                       stride=2, padding=1)
        self.conv = nn.Conv1d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(8, out_ch)
        self.act  = nn.SiLU()
        self.film = _FiLM(out_ch, cond_dim)

    def forward(self, x, skip, cond):
        h = self.up(x)
        h = torch.cat([h, skip], dim=1)
        h = self.act(self.norm(self.conv(h)))
        return self.film(h, cond)


class DiffusionUNet1D(nn.Module):
    T_EMB_DIM = 128
    C_EMB_DIM = 32
    COND_DIM  = 160   # T_EMB_DIM + C_EMB_DIM

    def __init__(self):
        super().__init__()
        cd = self.COND_DIM

        # ── timestep embedding ────────────────────────────────────────────────
        self.t_mlp = nn.Sequential(
            nn.Linear(self.T_EMB_DIM, self.T_EMB_DIM),
            nn.SiLU(),
            nn.Linear(self.T_EMB_DIM, self.T_EMB_DIM),
        )

        # ── class embedding (0=Stable, 1=Changing, 2=null) ───────────────────
        self.c_emb = nn.Embedding(3, self.C_EMB_DIM)
        self.c_mlp = nn.Linear(self.C_EMB_DIM, self.C_EMB_DIM)

        # ── conditioning projection ───────────────────────────────────────────
        self.cond_proj = nn.Linear(cd, cd)

        # ── encoder ──────────────────────────────────────────────────────────
        self.enc1 = _EncoderBlock(4,   64,  stride=1, cond_dim=cd)  # 80→80
        self.enc2 = _EncoderBlock(64,  128, stride=2, cond_dim=cd)  # 80→40
        self.enc3 = _EncoderBlock(128, 256, stride=2, cond_dim=cd)  # 40→20

        # ── bottleneck ───────────────────────────────────────────────────────
        self.bot_conv = nn.Conv1d(256, 256, kernel_size=3, padding=1)
        self.bot_norm = nn.GroupNorm(8, 256)
        self.bot_act  = nn.SiLU()
        self.bot_film = _FiLM(256, cd)

        # ── decoder ──────────────────────────────────────────────────────────
        self.dec1 = _DecoderBlock(256, 128, skip_ch=128, cond_dim=cd)  # 20→40
        self.dec2 = _DecoderBlock(128,  64, skip_ch=64,  cond_dim=cd)  # 40→80

        # ── output head ──────────────────────────────────────────────────────
        self.out = nn.Conv1d(64, 4, kernel_size=1)

    def _cond(self, t, c):
        t_emb  = self.t_mlp(_sinusoidal_embedding(t, self.T_EMB_DIM))
        c_emb  = self.c_mlp(self.c_emb(c))
        cond   = self.cond_proj(torch.cat([t_emb, c_emb], dim=1))
        return cond

    def forward(self, x, t, c):
        """x:(B,4,80)  t:(B,) long  c:(B,) long → (B,4,80)"""
        cond = self._cond(t, c)

        s1  = self.enc1(x,   cond)
        s2  = self.enc2(s1,  cond)
        s3  = self.enc3(s2,  cond)

        h   = self.bot_film(self.bot_act(self.bot_norm(self.bot_conv(s3))), cond)

        h   = self.dec1(h, s2, cond)
        h   = self.dec2(h, s1, cond)
        return self.out(h)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_model(X_L_norm, Y_L, X_U_norm, alphas_bar):
    best_path  = os.path.join(OUTPUT_DIR, "diffusion_model_best.pt")

    if os.path.isfile(best_path):
        print(f"\n  Found existing checkpoint — skipping training.")
        model = DiffusionUNet1D().to(DEVICE)
        model.load_state_dict(torch.load(best_path, map_location=DEVICE,
                                         weights_only=True))
        model.eval()
        print(f"  Loaded: {best_path}")
        return model, None   # no loss history

    print("\n" + "=" * 65)
    print("STEP 1 — Training")
    print("=" * 65)
    print(f"  Device={DEVICE}  Epochs={N_EPOCHS}  LR={LR}  Batch={BATCH_SIZE}")
    print(f"  T_L_MAX={T_L_MAX}  T_U_MAX={T_U_MAX}  CFG_dropout={CFG_DROPOUT}")

    model     = DiffusionUNet1D().to(DEVICE)
    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=N_EPOCHS, eta_min=1e-6)

    rng       = np.random.default_rng(SEED)
    N_L, N_U  = len(X_L_norm), len(X_U_norm)
    n_L_batch = int(BATCH_SIZE * LABELED_FRAC)   # 6
    n_U_batch = BATCH_SIZE - n_L_batch            # 10
    n_steps   = max(math.ceil(N_L / n_L_batch), math.ceil(N_U / n_U_batch))

    ab_np = alphas_bar   # numpy, used in forward_diffuse

    loss_hist, L_hist, U_hist = [], [], []
    best_loss  = float("inf")
    best_epoch = 0

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        ep_tot = ep_L = ep_U = 0.0

        for _ in range(n_steps):
            Li = rng.choice(N_L, n_L_batch, replace=N_L < n_L_batch)
            Ui = rng.choice(N_U, n_U_batch, replace=N_U < n_U_batch)

            # Pool L — [1, T_L_MAX], real labels + CFG dropout
            t_L = rng.integers(1, T_L_MAX + 1, size=n_L_batch).astype(np.int64)
            c_L = Y_L[Li].copy()
            c_L[rng.random(n_L_batch) < CFG_DROPOUT] = 2

            # Pool U — [1, T_U_MAX], always null token
            t_U = rng.integers(1, T_U_MAX + 1, size=n_U_batch).astype(np.int64)
            c_U = np.full(n_U_batch, 2, dtype=np.int64)

            def to_dev(arr):
                return torch.tensor(arr.transpose(0, 2, 1),
                                    dtype=torch.float32, device=DEVICE)

            xL = to_dev(X_L_norm[Li])   # (n_L, 4, W)
            xU = to_dev(X_U_norm[Ui])   # (n_U, 4, W)

            t_all = torch.tensor(np.concatenate([t_L, t_U]),
                                 dtype=torch.long, device=DEVICE)
            c_all = torch.tensor(np.concatenate([c_L, c_U]),
                                 dtype=torch.long, device=DEVICE)

            x_all = torch.cat([xL, xU], dim=0)
            x_t, eps = forward_diffuse(x_all, t_all, ab_np)

            optimizer.zero_grad()
            eps_pred = model(x_t, t_all, c_all)

            loss   = F.mse_loss(eps_pred, eps)
            loss_L = F.mse_loss(eps_pred[:n_L_batch], eps[:n_L_batch])
            loss_U = F.mse_loss(eps_pred[n_L_batch:], eps[n_L_batch:])

            loss.backward()
            optimizer.step()

            ep_tot += loss.item()
            ep_L   += loss_L.item()
            ep_U   += loss_U.item()

        ep_tot /= n_steps;  ep_L /= n_steps;  ep_U /= n_steps
        scheduler.step()

        loss_hist.append(ep_tot)
        L_hist.append(ep_L)
        U_hist.append(ep_U)

        if ep_tot < best_loss:
            best_loss  = ep_tot
            best_epoch = epoch
            torch.save(model.state_dict(), best_path)

        if epoch % 50 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d}/{N_EPOCHS}  "
                  f"loss={ep_tot:.4f}  L_loss={ep_L:.4f}  "
                  f"U_loss={ep_U:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    print(f"\n  Best loss: {best_loss:.4f} at epoch {best_epoch}")
    print(f"  Saved: {best_path}")

    # ── loss curve ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ep_x = np.arange(1, N_EPOCHS + 1)
    ax.plot(ep_x, loss_hist, color="steelblue", lw=1.5, label="Total loss")
    ax.plot(ep_x, L_hist,    color="green",     lw=1.2, ls="--", label="Pool L loss")
    ax.plot(ep_x, U_hist,    color="darkorange", lw=1.2, ls="--", label="Pool U loss")
    ax.set_xlabel("Epoch");  ax.set_ylabel("MSE loss")
    ax.set_title("Training Loss — Semi-supervised DDPM")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure_training_loss.png"), dpi=150)
    plt.close(fig)
    print(f"  Loss curve → {os.path.join(OUTPUT_DIR, 'figure_training_loss.png')}")

    # load best weights for inference
    model.load_state_dict(torch.load(best_path, map_location=DEVICE,
                                     weights_only=True))
    model.eval()
    return model, best_loss


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — DDIM INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def ddim_sample(model, x_noised, t_start, class_token, alphas_bar,
                n_steps=DDIM_STEPS, guidance_w=GUIDANCE_W, device=DEVICE):
    """
    x_noised   : (1, 4, 80) float32 tensor, already noised to t_start, on device
    class_token: int  0=Stable, 1=Changing
    Returns    : (1, 4, 80) float32 tensor in normalized space, on device
    """
    model.eval()
    x_t   = x_noised.clone().float().to(device)
    null  = torch.tensor([2],           dtype=torch.long, device=device)
    c_tok = torch.tensor([class_token], dtype=torch.long, device=device)

    step_size = max(1, t_start // n_steps)
    timesteps = list(range(t_start, 0, -step_size))
    if timesteps[-1] != 1:
        timesteps.append(1)

    for i in range(len(timesteps) - 1):
        t_curr = timesteps[i]
        t_prev = timesteps[i + 1]
        t_in   = torch.tensor([t_curr], dtype=torch.long, device=device)

        eps_uncond = model(x_t, t_in, null)
        eps_cond   = model(x_t, t_in, c_tok)
        eps_guided = eps_uncond + guidance_w * (eps_cond - eps_uncond)

        a_curr  = float(alphas_bar[t_curr])
        a_prev  = float(alphas_bar[t_prev])

        x0_pred = (x_t - math.sqrt(1.0 - a_curr) * eps_guided) / math.sqrt(a_curr)
        x0_pred = torch.clamp(x0_pred, -4.0, 4.0)
        x_t     = math.sqrt(a_prev) * x0_pred + math.sqrt(1.0 - a_prev) * eps_guided

    return x_t   # (1, 4, 80) normalized, on device


def generate_synthetic(model, X_U, alphas_bar, mu, sigma):
    """
    X_U  : (N_U, 80, 4) float64  raw Pool U windows
    mu   : (4,) Pool L normalization mean
    sigma: (4,) Pool L normalization std

    Returns
    -------
    syn_df          : DataFrame — ch610_mean … ch940_mean, class_label, window_idx
    syn_windows_raw : (N_U*2, 80, 4) float32  raw denormalized windows
                      order: [win0_c0, win0_c1, win1_c0, win1_c1, …]
    """
    print("\n" + "=" * 65)
    print("STEP 2 — DDIM Inference")
    print("=" * 65)
    print(f"  guidance_w={GUIDANCE_W}  DDIM steps={DDIM_STEPS}  T_U_MAX={T_U_MAX}")

    model.eval()
    rng_gen  = np.random.default_rng(SEED)
    records  = []
    win_list = []

    N_U    = len(X_U)
    a_t    = float(alphas_bar[T_U_MAX])
    diag_done = False

    for i, x_u_raw in enumerate(X_U):
        # 1. Normalize  (80, 4) → (1, 4, 80)
        x_u_norm = ((x_u_raw - mu[None, :]) / sigma[None, :]).astype(np.float32)
        x_u_t    = torch.tensor(x_u_norm.T[None], dtype=torch.float32, device=DEVICE)

        # 2. Add noise to T_U_MAX
        eps_init = torch.tensor(
            rng_gen.standard_normal(x_u_t.shape).astype(np.float32), device=DEVICE)
        x_noised = math.sqrt(a_t) * x_u_t + math.sqrt(1.0 - a_t) * eps_init

        # DIAGNOSTIC — first window only
        if not diag_done:
            var_norm = float(x_u_t.var().cpu())
            expected_std = math.sqrt(a_t * var_norm + (1.0 - a_t))
            print(f"\n  === DDIM DIAGNOSTIC (window 0) ===")
            print(f"  x_u_norm:  mean={float(x_u_t.mean()):.4f}  "
                  f"std={float(x_u_t.std()):.4f}")
            print(f"  x_noised:  mean={float(x_noised.mean()):.4f}  "
                  f"std={float(x_noised.std()):.4f}")
            print(f"  Expected x_noised std ≈ {expected_std:.4f}")
            print(f"    (= sqrt(a_t²·var_norm + (1−a_t)),  a_t={a_t:.4f})")

        # 3. Denoise for each class
        for c in [0, 1]:
            x_gen = ddim_sample(model, x_noised, T_U_MAX, c, alphas_bar)

            if not diag_done and c == 0:
                print(f"  x_gen_norm: mean={float(x_gen.mean()):.4f}  "
                      f"std={float(x_gen.std()):.4f}")
                print(f"    (should differ from x_noised if DDIM working)")

            # Denormalize: (1,4,80) → (80,4) → raw units
            x_gen_np  = x_gen.squeeze(0).cpu().numpy().T           # (80, 4)
            x_gen_raw = (x_gen_np * sigma[None, :] + mu[None, :]).astype(np.float32)

            # Channel means
            feat = x_gen_raw.mean(axis=0)   # (4,) [ch610, ch705, ch810, ch940]
            records.append({
                "ch610_mean": float(feat[0]),
                "ch705_mean": float(feat[1]),
                "ch810_mean": float(feat[2]),
                "ch940_mean": float(feat[3]),
                "class_label": c,
                "window_idx":  i,
            })
            win_list.append(x_gen_raw)

        diag_done = True

        if (i + 1) % 50 == 0 or (i + 1) == N_U:
            print(f"  {i + 1}/{N_U} windows processed")

    syn_df          = pd.DataFrame(records)
    syn_windows_raw = np.stack(win_list, axis=0)   # (N_U*2, 80, 4)

    n_c0 = int((syn_df["class_label"] == 0).sum())
    n_c1 = int((syn_df["class_label"] == 1).sum())
    print(f"\n  Total synthetic: {len(syn_df)}  (class 0: {n_c0}, class 1: {n_c1})")

    return syn_df, syn_windows_raw


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def _load_gamma():
    """Parse gamma from outputs/step0c_mmd.txt, or return None."""
    p = os.path.join("outputs", "step0c_mmd.txt")
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        for line in f:
            if "gamma" in line.lower() and "=" in line:
                parts = line.split("=", 1)
                if len(parts) == 2:
                    try:
                        return float(parts[1].strip())
                    except ValueError:
                        pass
    return None


def _median_gamma(X, Y, max_samples=1000):
    rng = np.random.default_rng(0)
    combined = np.vstack([X, Y]).astype(np.float64)
    if len(combined) > max_samples:
        combined = combined[rng.choice(len(combined), max_samples, replace=False)]
    norms = np.sum(combined ** 2, axis=1)
    sq = np.maximum(
        norms[:, None] + norms[None, :] - 2 * np.dot(combined, combined.T), 0)
    med = np.median(sq[np.triu_indices(len(combined), k=1)])
    return 1.0 / (2.0 * med) if med > 1e-10 else 1.0


def _rbf_mmd2(X, Y, gamma):
    n, m = len(X), len(Y)
    X = X.astype(np.float64);  Y = Y.astype(np.float64)
    xx = X @ X.T;  yy = Y @ Y.T;  xy = X @ Y.T
    sx = np.diag(xx);  sy = np.diag(yy)
    K_XX = np.exp(-gamma * np.maximum(sx[:, None] + sx[None, :] - 2 * xx, 0))
    K_YY = np.exp(-gamma * np.maximum(sy[:, None] + sy[None, :] - 2 * yy, 0))
    K_XY = np.exp(-gamma * np.maximum(sx[:, None] + sy[None, :] - 2 * xy, 0))
    np.fill_diagonal(K_XX, 0.0);  np.fill_diagonal(K_YY, 0.0)
    raw = K_XX.sum() / (n * (n - 1)) + K_YY.sum() / (m * (m - 1)) - 2.0 * K_XY.mean()
    if raw < -0.01:
        print(f"  WARNING: MMD² = {raw:.6f} is very negative — "
              "check kernel computation.")
    return max(0.0, float(raw))


def evaluate(X_L, X_U, syn_df, syn_windows_raw):
    print("\n" + "=" * 65)
    print("STEP 3 — Evaluation")
    print("=" * 65)

    # ── flatten to (N, 320) channel-major ─────────────────────────────────────
    def flat(X):
        return X.astype(np.float64).transpose(0, 2, 1).reshape(len(X), -1)

    X_L_flat   = flat(X_L)
    X_U_flat   = flat(X_U)
    X_syn_flat = flat(syn_windows_raw)

    gamma = _load_gamma()
    if gamma is None:
        print("  (step0c_mmd.txt not found — recomputing gamma)")
        gamma = _median_gamma(X_L_flat, X_U_flat)
    print(f"  gamma = {gamma:.4e}")

    # ── EVALUATION 1 — MMD Validation ────────────────────────────────────────
    print("\n  Computing MMD² values …")
    mmd_UL = _rbf_mmd2(X_U_flat,   X_L_flat,  gamma)
    mmd_SL = _rbf_mmd2(X_syn_flat, X_L_flat,  gamma)
    mmd_SU = _rbf_mmd2(X_syn_flat, X_U_flat,  gamma)

    ratio    = mmd_SL / mmd_UL if mmd_UL > 1e-12 else float("inf")
    ok_1     = mmd_SL < mmd_UL
    ok_2     = mmd_SU > mmd_SL
    working  = ok_1 and ok_2

    w = 56
    lines = [
        "╔" + "═" * w + "╗",
        "║" + "  MMD² VALIDATION — Generation Quality".center(w) + "║",
        "╠" + "═" * w + "╣",
        "║" + f"  MMD²(Pool U, Pool L)   baseline domain gap : {mmd_UL:.4f}".ljust(w) + "║",
        "║" + f"  MMD²(Synthetic, Pool L) want < baseline   : {mmd_SL:.4f}".ljust(w) + "║",
        "║" + f"  MMD²(Synthetic, Pool U) want > Syn vs L   : {mmd_SU:.4f}".ljust(w) + "║",
        "╠" + "═" * w + "╣",
        "║" + f"  Improvement ratio MMD(Syn,L)/MMD(U,L)     : {ratio:.4f}".ljust(w) + "║",
        "║" + f"  Success 1 — Syn closer to L than U was    : {'YES' if ok_1 else 'NO'}".ljust(w) + "║",
        "║" + f"  Success 2 — Syn further from U than L     : {'YES' if ok_2 else 'NO'}".ljust(w) + "║",
        "╠" + "═" * w + "╣",
        "║" + f"  Overall: {'GENERATION WORKING' if working else 'NOT WORKING'}".ljust(w) + "║",
        "╚" + "═" * w + "╝",
    ]
    for ln in lines:
        print(ln)

    if ok_1:
        print("  ✓ Synthetic is closer to clean Pool L than raw Pool U was — "
              "generation working")
    else:
        print("  ✗ WARNING: Synthetic not closer to Pool L than Pool U — "
              "check DDIM inference")
    print(f"  Improvement ratio: {ratio:.4f}  (target: < 1.0, lower is better)")

    txt_path = os.path.join(OUTPUT_DIR, "step1_mmd_validation.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        f.write(f"\nImprovement ratio: {ratio:.4f}\n")
    print(f"  Saved → {txt_path}")

    # ── MMD bar chart ─────────────────────────────────────────────────────────
    mmd_lbls = ["MMD²(U,L)\nBaseline", "MMD²(Syn,L)\nTarget↓", "MMD²(Syn,U)\nTarget↑"]
    mmd_vals = [mmd_UL, mmd_SL, mmd_SU]
    clrs     = ["tomato", "mediumseagreen", "darkorange"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(mmd_lbls, mmd_vals, color=clrs, alpha=0.85, edgecolor="white")
    ax.axhline(mmd_UL, color="tomato", linestyle="--", lw=1.5,
               label=f"Baseline MMD²(U,L) = {mmd_UL:.4f}")
    for bar, v in zip(bars, mmd_vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + max(mmd_vals) * 0.01,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    # annotate improvement ratio on the Syn,L bar
    ax.text(bars[1].get_x() + bars[1].get_width() / 2,
            mmd_SL / 2,
            f"ratio={ratio:.2f}",
            ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    ax.set_ylabel("MMD²")
    ax.set_title("Generation Quality: MMD² Validation")
    ax.legend(fontsize=9)
    plt.tight_layout()
    mmd_fig = os.path.join(OUTPUT_DIR, "figure_mmd_validation.png")
    fig.savefig(mmd_fig, dpi=150);  plt.close(fig)
    print(f"  Saved → {mmd_fig}")

    # ── EVALUATION 2 — Visual Inspection ─────────────────────────────────────
    print("\n  Visual inspection …")
    rng_vis = np.random.default_rng(SEED)
    vis_idx = rng_vis.choice(len(X_U), min(5, len(X_U)), replace=False)

    # syn_windows_raw order: [win0_c0, win0_c1, win1_c0, win1_c1, …]
    for fig_n, wi in enumerate(vis_idx):
        x_u_raw   = X_U[wi]                       # (80, 4) original
        x_gen_c0  = syn_windows_raw[2 * wi]        # (80, 4) class 0
        x_gen_c1  = syn_windows_raw[2 * wi + 1]   # (80, 4) class 1

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ci, (ax, ch) in enumerate(zip(axes, KEY_CHANNELS)):
            ax.plot(x_u_raw[:, ci],  color="steelblue",   lw=1.5, label="Pool U (raw)")
            ax.plot(x_gen_c0[:, ci], color="darkorange",  lw=1.2, ls="--", label="Gen class 0")
            ax.plot(x_gen_c1[:, ci], color="green",       lw=1.2, ls=":",  label="Gen class 1")
            ax.set_title(ch)
            ax.set_xlabel("sample")
            if ci == 0:
                ax.legend(fontsize=7)
        fig.suptitle(f"Window {wi} — Pool U vs Generated (class 0 and 1)")
        plt.tight_layout()
        vp = os.path.join(OUTPUT_DIR, f"figure_visual_window_{fig_n}.png")
        fig.savefig(vp, dpi=130);  plt.close(fig)

    print("  Visual inspection figures saved.")
    print("  CHECK: Generated signals should look flatter and less spiky "
          "than Pool U inputs.")
    print("  CHECK: Class 0 and class 1 outputs should differ slightly "
          "from each other.")

    # ── EVALUATION 3 — PCA of feature distributions ───────────────────────────
    print("\n  Feature-space PCA …")
    feat_L   = X_L.mean(axis=1)                                # (N_L, 4)
    feat_U   = X_U.mean(axis=1)                                # (N_U, 4)
    feat_cols = ["ch610_mean", "ch705_mean", "ch810_mean", "ch940_mean"]
    feat_syn  = syn_df[feat_cols].values                        # (N_syn, 4)
    syn_lbl   = syn_df["class_label"].values

    all_feat = np.vstack([feat_L, feat_U, feat_syn]).astype(np.float64)
    pca      = PCA(n_components=2, random_state=SEED)
    proj     = pca.fit_transform(all_feat)
    ev       = pca.explained_variance_ratio_ * 100

    nL, nU  = len(feat_L), len(feat_U)
    L_p = proj[:nL];  U_p = proj[nL:nL+nU];  S_p = proj[nL+nU:]
    m0  = syn_lbl == 0;  m1 = syn_lbl == 1

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(L_p[:,0], L_p[:,1], c="steelblue",  marker="o",
               alpha=0.85, s=60,  label=f"Pool L real (n={nL})", zorder=4)
    ax.scatter(U_p[:,0], U_p[:,1], c="darkorange", marker=".",
               alpha=0.35, s=25,  label=f"Pool U raw  (n={nU})", zorder=2)
    ax.scatter(S_p[m0,0], S_p[m0,1], c="green", marker="^",
               alpha=0.55, s=30, label=f"Synthetic C0 (n={m0.sum()})", zorder=3)
    ax.scatter(S_p[m1,0], S_p[m1,1], c="red",   marker="^",
               alpha=0.55, s=30, label=f"Synthetic C1 (n={m1.sum()})", zorder=3)
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% var)")
    ax.set_title("Feature Space PCA: Real vs Synthetic")
    ax.legend(fontsize=8)
    plt.tight_layout()
    pca_fig = os.path.join(OUTPUT_DIR, "figure_feature_pca.png")
    fig.savefig(pca_fig, dpi=150);  plt.close(fig)
    print(f"  Saved → {pca_fig}")

    return {"mmd_UL": mmd_UL, "mmd_SL": mmd_SL, "mmd_SU": mmd_SU,
            "ratio": ratio, "working": working}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "╔" + "═" * 63 + "╗")
    print("║" + " STEP 1 — Train + Infer + Evaluate".center(63) + "║")
    print("╚" + "═" * 63 + "╝")

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # ── Noise schedule ────────────────────────────────────────────────────────
    alphas_bar = build_alphas_bar(T, S_COSINE)
    print(f"\n  alphas_bar[0]    = {alphas_bar[0]:.6f}  (expect 1.0)")
    print(f"  alphas_bar[425]  = {alphas_bar[T_L_MAX]:.6f}  (expect ~0.6098)")
    print(f"  alphas_bar[575]  = {alphas_bar[T_U_MAX]:.6f}  (expect ~0.3782)")
    print(f"  alphas_bar[1000] = {alphas_bar[T]:.6f}  (expect ~0.0)")

    # ── Load data ─────────────────────────────────────────────────────────────
    X_L, Y_L, X_U, _ = load_all_data()

    # ── Normalization ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("NORMALIZATION")
    print("=" * 65)
    mu, sigma = get_normalization_stats(X_L)

    X_L_norm = normalize(X_L, mu, sigma)
    X_U_norm = normalize(X_U, mu, sigma)

    ch940_L = X_L_norm[:, :, 3].ravel()
    ch940_U = X_U_norm[:, :, 3].ravel()
    print(f"  Pool L ch940 after norm: mean={ch940_L.mean():.4f}  std={ch940_L.std():.4f}")
    print(f"  Pool U ch940 after norm: mean={ch940_U.mean():.4f}  std={ch940_U.std():.4f}"
          "  (shifted ok)")

    # ── Step 1: Train (or load) ───────────────────────────────────────────────
    model, best_loss = train_model(X_L_norm, Y_L, X_U_norm, alphas_bar)

    # ── Step 2: Generate synthetic samples ────────────────────────────────────
    syn_df, syn_windows_raw = generate_synthetic(model, X_U, alphas_bar, mu, sigma)

    syn_csv = os.path.join(OUTPUT_DIR, "synthetic_labeled.csv")
    syn_df.to_csv(syn_csv, index=False)
    print(f"  Saved → {syn_csv}")

    win_npy = os.path.join(OUTPUT_DIR, "synthetic_windows.npy")
    np.save(win_npy, syn_windows_raw)
    print(f"  Saved → {win_npy}  shape={syn_windows_raw.shape}")

    # ── Step 3: Evaluate ─────────────────────────────────────────────────────
    eval_res = evaluate(X_L, X_U, syn_df, syn_windows_raw)

    # ── Final print ───────────────────────────────────────────────────────────
    best_loss_str = f"{best_loss:.4f}" if best_loss is not None else "loaded from ckpt"
    w = 52
    print("\n╔" + "═" * w + "╗")
    print("║" + "  STEP 1 COMPLETE".center(w) + "║")
    print("╠" + "═" * w + "╣")
    print("║" + f"  Training loss (best)    : {best_loss_str}".ljust(w) + "║")
    print("║" + f"  MMD improvement ratio   : {eval_res['ratio']:.4f}".ljust(w) + "║")
    print("║" + f"  Generation quality      : "
          f"{'WORKING' if eval_res['working'] else 'NOT WORKING'}".ljust(w) + "║")
    print("╚" + "═" * w + "╝")

    if not eval_res["working"]:
        print("\nSTOP — Do not proceed to downstream classification until "
              "generation quality passes.\nCheck DDIM diagnostic output above.")
    else:
        print("\nReady to proceed to downstream classification experiments.")

    print(f"\n  Output files in {OUTPUT_DIR}/:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"    {f}")
    print()


if __name__ == "__main__":
    main()
