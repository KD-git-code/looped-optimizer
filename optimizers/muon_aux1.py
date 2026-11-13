
import torch
from .base import Combined, split_params
from .muon import Muon, stats, plot

NAME = "muon_aux1"
DEFAULT_LRS = [0.005, 0.01, 0.02]
AUX_MULT = 1.0          # AdamW lr for embeddings/head/norms = muon lr * 1.0

def build(model, cfg, lr):
    mats, other = split_params(model)
    return Combined([Muon(mats, lr=lr, weight_decay=cfg.weight_decay),
                     torch.optim.AdamW(other, lr=lr * AUX_MULT, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)])
