
import torch
from .base import panel, figure

NAME = "sgd"
DEFAULT_LRS = [0.03, 0.1, 0.3, 1.0]     # starting guesses, adjust after the smoke test

def build(model, cfg, lr):
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=cfg.weight_decay)

def stats(opt):
    sq = 0.0
    for g in opt.param_groups:
        for p in g["params"]:
            b = opt.state[p].get("momentum_buffer")
            if b is not None: sq += b.float().pow(2).sum()
    return {"momentum_norm": float(sq) ** 0.5}

def plot(runs):
    """SGD: how much the momentum buffer accumulates relative to the raw gradient."""
    fig, ax = figure(2, "SGD + Nesterov momentum")
    panel(ax[0], runs, "momentum_norm", "||momentum buffer||")
    panel(ax[1], runs, "momentum_norm", "||buffer|| / ||grad||", ratio_to="grad_norm")
    ax[0].legend(fontsize=7); fig.tight_layout(); return fig
