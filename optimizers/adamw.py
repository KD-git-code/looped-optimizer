
import torch
from .base import panel, figure

NAME = "adamw"
DEFAULT_LRS = [3e-4, 1e-3, 3e-3, 1e-2]

def build(model, cfg, lr, clip=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    opt.clip_norm = clip
    return opt

def stats(opt):
    upd_sq, n, v_sum = 0.0, 0, 0.0
    for g in opt.param_groups:
        b1, b2 = g["betas"]; eps = g["eps"]
        for p in g["params"]:
            st = opt.state.get(p)
            if not st: continue
            t = float(st["step"])
            m = st["exp_avg"] / (1 - b1 ** t); v = st["exp_avg_sq"] / (1 - b2 ** t)
            upd_sq += (m / (v.sqrt() + eps)).pow(2).sum(); v_sum += v.sqrt().sum(); n += p.numel()
    if n == 0: return {"adam_update_rms": 0.0, "sqrt_v_mean": 0.0}
    return {"adam_update_rms": float(upd_sq / n) ** 0.5, "sqrt_v_mean": float(v_sum / n)}

def plot(runs):
    """Adam: normalised update magnitude and the second-moment scale it divides by."""
    fig, ax = figure(2, "AdamW")
    panel(ax[0], runs, "adam_update_rms", "RMS of m_hat/(sqrt(v_hat)+eps)")
    panel(ax[1], runs, "sqrt_v_mean", "mean sqrt(v_hat)", logy=True)
    ax[0].legend(fontsize=7); fig.tight_layout(); return fig
