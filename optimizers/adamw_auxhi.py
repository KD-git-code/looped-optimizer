
import torch
from .base import Combined, split_params
from .adamw_core import stats, plot

NAME = "adamw_auxhi"
DEFAULT_LRS = [3e-3, 1e-2]
CORE_LR = 3e-4          # fixed, known-good for the core; the swept lr goes to everything else

def build(model, cfg, lr):
    mats, other = split_params(model)
    mk = lambda ps, l: torch.optim.AdamW(ps, lr=l, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    return Combined([mk(mats, CORE_LR), mk(other, lr)])
