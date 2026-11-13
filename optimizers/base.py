
import numpy as np
import torch
import matplotlib.pyplot as plt

class Combined:
    """Several torch optimizers behind one interface (e.g. Muon for matrices + AdamW for the rest)."""
    def __init__(self, opts):
        self.opts = opts
        self.clip_norm = None
    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]
    @property
    def needs_step_grads(self):
        return any(getattr(o, "needs_step_grads", False) for o in self.opts)
    @property
    def state(self):                       # not used by the training loop, but handy for stats/debugging
        return {k: v for o in self.opts for k, v in o.state.items()}
    def step(self, **kw):
        for o in self.opts:
            if getattr(o, "needs_step_grads", False): o.step(**kw)
            else: o.step()
    def zero_grad(self, set_to_none=True):
        for o in self.opts: o.zero_grad(set_to_none=set_to_none)
    def state_dict(self):
        return [o.state_dict() for o in self.opts]

def split_params(model):
    """Hidden 2-D matrices of the shared core vs everything else (embeddings, norms, head, positions)."""
    mats, other = [], []
    for n, p in model.named_parameters():
        (mats if (n.startswith("core.") and p.ndim == 2) else other).append(p)
    return mats, other

def run_label(h): return f"T={h['T']} lr={h['lr']:g}"

def panel(ax, runs, key, ylabel, logy=False, ratio_to=None):
    for h in runs[:8]:
        y = np.array(h["opt_stats"].get(key, []), float)
        if ratio_to: y = y / np.maximum(np.array(h[ratio_to][:len(y)], float), 1e-12)
        ax.plot(h["stat_steps"][:len(y)], y, lw=1, label=run_label(h))
    ax.set_xlabel("step"); ax.set_ylabel(ylabel); ax.grid(alpha=.3)
    if logy: ax.set_yscale("log")

def figure(n, title):
    fig, axs = plt.subplots(1, n, figsize=(5 * n, 3.6)); fig.suptitle(title)
    return fig, np.atleast_1d(axs)
