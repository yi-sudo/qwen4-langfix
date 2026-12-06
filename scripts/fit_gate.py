"""Fit the confidence gate (v4) and write it into the correction file.

    p = softmax(D·h + b);  g = clamp((max(p) - t0) / (t1 - t0), 0, 1)
    logits += β · (g · A·p + (1 - g) · agreed)

agreed[v] is the mildest penalty token v gets from any plausible language (p_k >= rho, and always the top one), and
0 when no language of the probe uses v's script at all. When the probe is sure (g = 1) this is the v3c correction.
When it is unsure, which is where a language outside the probe lands, only what all the candidates agree on is kept:
Han in a Latin-script text stays penalized, accented letters are free as soon as one candidate uses them (issue #2),
and a script that no probe language claims (Tamil, Georgian) is left alone. Scaling the whole correction by g alone
was tried first; it also dropped the Han penalty in German written after English thinking (5/12 answers with Han).

  LANGFIX_HCAP=hcap_ds3.pt,hcap_v4new.pt python fit_gate.py langfix_v4.pt hcap_cal.pt [hcap_cal2.pt ...]

  - in-probe languages: the held-out 20 % of each language in LANGFIX_HCAP. The gate must keep at least KEEP (0.97)
    of the foreign-script mass the ungated correction removes, in every one of them whose foreign-script mass is at
    least GATE_MINMASS (0.1 %; English, at 0.04 %, has almost nothing to remove).
  - held-out languages (hcap_cal*.pt; captures of languages that are not in the file's probe): the gate should
    remove as much of the correction's damage there as it can (NLL of the text the model wrote with the fix off).
Among the (t0, t1) that satisfy the first condition, the one with the lowest held-out damage is written as gate_t0,
gate_t1. Also prints the top-probability quantiles per language.
"""
import os, sys, json, itertools
import torch
from config import MODEL_DIR, WORK_DIR
from hcap_util import load_hcap, split, token_classes, lm_head, CLS, agree_table, correction_parts

dev = "cuda"; torch.manual_seed(0)
FILE = sys.argv[1]; CAL = sys.argv[2:]
KEEP = float(os.environ.get("GATE_KEEP", "0.97")); NPER = int(os.environ.get("GATE_TOKENS", "4000"))
# languages whose foreign-script mass is below this (English: 0.04 %) do not constrain the gate
MINMASS = float(os.environ.get("GATE_MINMASS", "0.001"))
RHO = float(os.environ.get("GATE_RHO", "0.1"))
d = torch.load(os.path.join(WORK_DIR, FILE)); langs = list(d["langs"]); K = len(langs)
D, b, A, beta = d["D"].to(dev).float(), d["b"].to(dev).float(), d["A"].to(dev).float(), float(d["beta"])
W = lm_head(MODEL_DIR, dev); cls = token_classes(MODEL_DIR).to(dev)
acc_mask = cls == CLS.index("latin_acc")
U_, inv_ = agree_table(A)
G = torch.linspace(0, 1, 11, device=dev)                        # gate values evaluated exactly; others interpolated

H, Y, L, hl = load_hcap(os.environ.get("LANGFIX_HCAP", "hcap_ds3.pt").split(","))
assert hl == langs, ("the captures' languages differ from the file's", hl, langs)
te = ~split(L, K)
U = torch.zeros(K, len(CLS))
for i in range(K): U[i] = torch.bincount(cls.cpu()[Y[L == i]], minlength=len(CLS)).float(); U[i] /= U[i].sum()


def run(Hs, Ys, foreign):
    """per token: top probe probability, and at each gate value in G (0: agreed only, 1: the full v3c correction):
    NLL of the written token, foreign-script mass, accented-token mass"""
    pm, nll, fm, am = [], [], [], []
    fmask = foreign[cls] if foreign is not None else None
    for i in range(0, len(Hs), 500):
        h = Hs[i:i + 500].to(dev); y = Ys[i:i + 500].to(dev)
        with torch.no_grad():
            z0 = (h @ W.t()).float(); p = torch.softmax(h.float() @ D.t() + b, -1)
            full, agreed = correction_parts(p, A, U_, inv_, RHO); full, agreed = beta * full, beta * agreed
            pm.append(p.max(-1).values)
            n_, f_, a_ = [], [], []
            for g in list(G) + [None]:                    # the last column: no correction at all
                lp = (z0 + (0 if g is None else agreed + g * (full - agreed))).log_softmax(-1); pr = lp.exp()
                n_.append(-lp.gather(1, y[:, None]).squeeze(1))
                f_.append(pr[:, fmask].sum(1) if fmask is not None else torch.zeros(len(y), device=dev))
                a_.append(pr[:, acc_mask].sum(1))
            nll.append(torch.stack(n_, 1)); fm.append(torch.stack(f_, 1)); am.append(torch.stack(a_, 1))
    return torch.cat(pm), torch.cat(nll), torch.cat(fm), torch.cat(am)


def at(x, g):
    """x [n, 12] sampled at G (+ the uncorrected column 11); value at each row's gate g [n]"""
    j = (g * 10).clamp(0, 10); lo = j.floor().long().clamp(max=9); w = j - lo
    return x.gather(1, lo[:, None]).squeeze(1) * (1 - w) + x.gather(1, (lo + 1)[:, None]).squeeze(1) * w


inp = {}
for i, l in enumerate(langs):
    m = (te & (L == i)).nonzero().squeeze(1)[:NPER]
    own = U[i] > 0.002; own[0] = True
    inp[l] = run(H[m], Y[m], (~own).to(dev))
cal = {}
if CAL:
    Hc, Yc, Lc, cl = load_hcap(CAL)
    for i, l in enumerate(cl):
        if l in langs: continue
        m = (Lc == i).nonzero().squeeze(1)[:NPER]
        cal[l] = run(Hc[m], Yc[m], None)

q = torch.tensor([0.05, 0.1, 0.25, 0.5], device=dev)
print("top probe probability, quantiles 5/10/25/50 %")
for l, (pm, *_ ) in list(inp.items()) + list(cal.items()):
    print(f"  {l:8s} {'held-out' if l in cal else '        '} " + " ".join(f"{v:.3f}" for v in torch.quantile(pm, q).tolist()))


def evaluate(t0, t1):
    keep, harm = {}, {}
    for l, (pm, nll, fm, am) in inp.items():
        g = torch.ones_like(pm) if t1 <= t0 else ((pm - t0) / (t1 - t0)).clamp(0, 1)
        f0, f1, fg = fm[:, 11].mean(), fm[:, 10].mean(), at(fm, g).mean()
        if f0 < MINMASS: continue
        keep[l] = ((f0 - fg) / (f0 - f1).clamp_min(1e-9)).item()
    for l, (pm, nll, fm, am) in cal.items():
        g = torch.ones_like(pm) if t1 <= t0 else ((pm - t0) / (t1 - t0)).clamp(0, 1)
        n0 = nll[:, 11].mean(); harm[l] = ((at(nll, g).mean() - n0) / n0 * 100).item()
    return keep, harm


rows = []
for t0, t1 in itertools.product([0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9],
                                [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]):
    if t1 <= t0: continue
    keep, harm = evaluate(t0, t1)
    rows.append((t0, t1, min(keep.values()), min(keep, key=keep.get), sum(keep.values()) / len(keep),
                 sum(harm.values()) / max(1, len(harm)), harm, keep))
keep1, harm1 = evaluate(0, 0)
print(f"no gate: held-out NLL change {sum(harm1.values()) / max(1, len(harm1)):+.2f} %  " + " ".join(f"{l}:{v:+.1f}%" for l, v in harm1.items()))
ok = [r for r in rows if r[2] >= KEEP]
for r in sorted(rows, key=lambda r: r[5])[:15]:
    print(f"t0={r[0]:.2f} t1={r[1]:.2f}  keep min {r[2]:.3f} ({r[3]}) mean {r[4]:.3f}  held-out NLL {r[5]:+.2f} %"
          f"  {'ok' if r[2] >= KEEP else ''}")
best = min(ok, key=lambda r: r[5])
print(f"\nchosen t0={best[0]} t1={best[1]}: keep min {best[2]:.3f} ({best[3]}), held-out NLL change {best[5]:+.2f} % "
      f"(no gate {sum(harm1.values()) / max(1, len(harm1)):+.2f} %)")
print("  held-out per language:", " ".join(f"{l}:{harm1[l]:+.1f}%->{v:+.1f}%" for l, v in best[6].items()))
print("  kept foreign-mass removal per language:", " ".join(f"{l}:{v:.3f}" for l, v in best[7].items()))
for l, (pm, nll, fm, am) in cal.items():
    g = ((pm - best[0]) / (best[1] - best[0])).clamp(0, 1)
    print(f"  {l}: accented-token mass base {am[:, 11].mean():.4f}  no gate {am[:, 10].mean():.4f}  gate {at(am, g).mean():.4f}"
          f"  mean gate {g.mean():.3f}")
if os.environ.get("GATE_WRITE", "1") == "1":
    d["gate_t0"], d["gate_t1"], d["gate_rho"] = float(best[0]), float(best[1]), RHO
    torch.save(d, os.path.join(WORK_DIR, FILE)); print("wrote gate into", FILE)
json.dump({"chosen": best[:6], "no_gate_heldout": harm1, "grid": [r[:6] for r in rows]},
          open(os.path.join(WORK_DIR, FILE.replace(".pt", "_gate.json")), "w"), indent=1)
