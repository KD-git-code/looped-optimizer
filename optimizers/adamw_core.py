
import torch
from .base import Combined, split_params, panel, figure
from . import adamw

NAME = "adamw_core"
DEFAULT_LRS = [3e-3, 1e-2]
CORE_MULT, AUX_MULT = 1.0, 0.1

def build(model, cfg, lr):
    mats, other = split_params(model)
    mk = lambda ps, l: torch.optim.AdamW(ps, lr=l, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    return Combined([mk(mats, lr * CORE_MULT), mk(other, lr * AUX_MULT)])

def stats(opt):
    a, b = adamw.stats(opt.opts[0]), adamw.stats(opt.opts[1])
    return {"core_update_rms": a["adam_update_rms"], "aux_update_rms": b["adam_update_rms"], "core_sqrt_v": a["sqrt_v_mean"]}

def plot(runs):
    fig, ax = figure(3, "Split AdamW: core matrices vs embeddings/head/norms")
    panel(ax[0], runs, "core_update_rms", "core: RMS m_hat/sqrt(v_hat)")
    panel(ax[1], runs, "aux_update_rms", "aux: RMS m_hat/sqrt(v_hat)")
    panel(ax[2], runs, "core_sqrt_v", "core: mean sqrt(v_hat)", logy=True)
    ax[0].legend(fontsize=7); fig.tight_layout(); return fig
