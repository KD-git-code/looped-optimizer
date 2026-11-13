
import torch
from .base import Combined, split_params, panel, figure

NAME = "muon"
DEFAULT_LRS = [0.005, 0.01, 0.02, 0.05]
AUX_LR_MULT = 0.1      # AdamW lr for embeddings/head/norms = muon lr * this (keeps a single swept knob)

def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tr = X.size(0) > X.size(1)
    if tr: X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay))
        z = torch.zeros(())
        self.last = dict(mom_sq=z, upd_sq=z, n=1)
    @torch.no_grad()
    def step(self, closure=None, **kw):
        mom_sq = upd_sq = 0.0; n = 0
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                st = self.state[p]
                if "buf" not in st: st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.lerp_(p.grad, 1 - g["momentum"])
                u = p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
                u = newton_schulz(u, g["ns_steps"]).to(p.dtype)
                u = u * max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u, alpha=-g["lr"])
                mom_sq = mom_sq + buf.float().pow(2).sum(); upd_sq = upd_sq + u.float().pow(2).sum(); n += u.numel()
        self.last = dict(mom_sq=mom_sq, upd_sq=upd_sq, n=max(n, 1))

def build(model, cfg, lr):
    mats, other = split_params(model)
    return Combined([
        Muon(mats, lr=lr, weight_decay=cfg.weight_decay),
        torch.optim.AdamW(other, lr=lr * AUX_LR_MULT, betas=(0.9, 0.95), weight_decay=cfg.weight_decay),
    ])

def stats(opt):
    l = [o for o in opt.opts if isinstance(o, Muon)][0].last
    return {"momentum_norm": float(l["mom_sq"]) ** 0.5, "update_rms": float(l["upd_sq"] / l["n"]) ** 0.5}

def plot(runs):
    """Muon: orthogonalised updates should have ~constant magnitude regardless of gradient scale."""
    fig, ax = figure(2, "Muon (+ AdamW on non-matrix params)")
    panel(ax[0], runs, "momentum_norm", "||momentum buffer|| (matrices)")
    panel(ax[1], runs, "update_rms", "RMS of orthogonalised update")
    ax[0].legend(fontsize=7); fig.tight_layout(); return fig
