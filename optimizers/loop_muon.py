
import torch
from .base import Combined, split_params, panel, figure
from .muon import newton_schulz, AUX_LR_MULT

DEFAULT_LRS = [0.01, 0.02]

class LoopMuon(torch.optim.Optimizer):
    needs_step_grads = True
    def __init__(self, params, names, lr=0.02, momentum=0.95, ns_steps=5, weight_decay=0.0, alpha=1.0, split0=False):
        super().__init__(list(params), dict(lr=lr, momentum=momentum, ns_steps=ns_steps, weight_decay=weight_decay))
        self.names, self.alpha, self.split0, self.last = names, alpha, split0, {}

    @torch.no_grad()
    def step(self, closure=None, step_grads=None):
        T = len(step_grads)
        plist = [(p, self.names[id(p)]) for g in self.param_groups for p in g["params"]]
        n = torch.stack([torch.sqrt(sum(step_grads[t][nm].float().pow(2).sum() for _, nm in plist)) for t in range(T)])
        w = (n / n.mean().clamp_min(1e-30)).clamp_min(1e-12) ** (-self.alpha)   # alpha=0 -> plain sum (= Muon)
        groups = [[0], list(range(1, T))] if (self.split0 and T > 1) else [list(range(T))]
        upd_sq, cnt = 0.0, 0
        for g in self.param_groups:
            mom, lr = g["momentum"], g["lr"]
            for p in g["params"]:
                nm = self.names[id(p)]; st = self.state[p]; u = 0
                for k, grp in enumerate(groups):
                    G = sum(w[t] * step_grads[t][nm].float() for t in grp)
                    key = f"buf{k}"
                    if key not in st: st[key] = torch.zeros_like(p)
                    st[key].lerp_(G, 1 - mom)
                    u = u + newton_schulz(G.lerp(st[key], mom), g["ns_steps"]).float()
                u = (u / len(groups) ** 0.5) * max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.mul_(1 - lr * g["weight_decay"]); p.add_(u.to(p.dtype), alpha=-lr)
                upd_sq = upd_sq + u.pow(2).sum(); cnt += u.numel()
        self.last = dict(n0=n[0], nl=n[-1], upd_sq=upd_sq, cnt=max(cnt, 1))

def build(model, cfg, lr, alpha=1.0, split0=False, aux_mult=AUX_LR_MULT):
    mats, other = split_params(model)
    names = {id(p): n for n, p in model.core.named_parameters()}
    return Combined([
        LoopMuon(mats, names, lr=lr, weight_decay=cfg.weight_decay, alpha=alpha, split0=split0),
        torch.optim.AdamW(other, lr=lr * aux_mult, betas=(0.9, 0.95), weight_decay=cfg.weight_decay),
    ])

def stats(opt):
    l = [o for o in opt.opts if isinstance(o, LoopMuon)][0].last
    return {"step_norm_first": float(l["n0"]), "step_norm_last": float(l["nl"]),
            "imbalance": float(l["n0"] / l["nl"].clamp_min(1e-30)), "update_rms": float(l["upd_sq"] / l["cnt"]) ** 0.5}

def plot(runs):
    fig, ax = figure(3, "Loop-aware Muon: per-step gradient balance")
    panel(ax[0], runs, "step_norm_first", "||g_step0||", logy=True)
    panel(ax[1], runs, "imbalance", "||g_first|| / ||g_last|| (before reweighting)", logy=True)
    panel(ax[2], runs, "update_rms", "RMS of update")
    ax[0].legend(fontsize=7); fig.tight_layout(); return fig
