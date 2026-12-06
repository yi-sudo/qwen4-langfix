"""Shared helpers for the v4 fit: merge hidden-state captures and classify tokens by script."""
import os, json, base64, re
import torch
from config import WORK_DIR


def load_hcap(files):
    """Merge collect_h.py captures. Labels are remapped onto the sorted union of their language names. Rows keep
    their order within each language, so the 80/20 split per language of the first file is unchanged."""
    Hs, Ys, Ls, names = [], [], [], []
    parts = []
    for f in files:
        d = torch.load(f if os.path.isabs(f) else os.path.join(WORK_DIR, f))
        parts.append(d); names += [l for l in d["langs"] if l not in names]
    langs = sorted(names)
    for d in parts:
        remap = torch.tensor([langs.index(l) for l in d["langs"]])
        Hs.append(d["H"]); Ys.append(d["Y"]); Ls.append(remap[d["L"]])
    return torch.cat(Hs), torch.cat(Ys), torch.cat(Ls), langs


def split(L, K, frac=0.8):
    """first 80 % of each language's rows train, the rest test (as in fit_probe.py)"""
    tr = torch.zeros(len(L), dtype=torch.bool)
    for i in range(K):
        ids = (L == i).nonzero().squeeze(1); tr[ids[:int(len(ids) * frac)]] = True
    return tr


CLS = ["neutral", "han_simp", "han_simp_jis", "han_trad", "han_shared", "kana", "hangul", "thai", "cyr", "greek", "arabic",
       "hebrew", "deva", "beng", "other_script", "ascii_lower", "ascii_other", "latin_acc"]
RX = [("kana", r"[぀-ヿ]"), ("hangul", r"[가-힯ᄀ-ᇿ]"), ("thai", r"[฀-๿]"), ("cyr", r"[Ѐ-ӿ]"), ("greek", r"[Ͱ-Ͽ]"),
      ("arabic", r"[؀-ۿݐ-ݿ]"), ("hebrew", r"[֐-׿]"), ("deva", r"[ऀ-ॿ]"), ("beng", r"[ঀ-৿]"),
      ("other_script", r"[਀-෿ༀ-႟Ⴀ-ჿក-៿԰-֏຀-໿]")]


def token_classes(model_dir, V=248320):
    """the script class of every token, as in fit_penalty.py"""
    import opencc
    s2t = opencc.OpenCC("s2t"); t2s = opencc.OpenCC("t2s")
    def b5(c):
        try: x = c.encode("cp950"); return 0xA440 <= (x[0] << 8 | x[1]) <= 0xC67E
        except Exception: return False
    def jis(x):
        try: x.encode("cp932"); return True
        except UnicodeEncodeError: return False
    cls = torch.zeros(V, dtype=torch.long)
    for l in open(f"{model_dir}/tiktoken.model"):
        bb, r = l.split(); t = int(r)
        try: s = base64.b64decode(bb).decode("utf-8")
        except UnicodeDecodeError: continue
        c = "neutral"
        for nm, rx in RX:
            if re.search(rx, s): c = nm; break
        else:
            if re.search(r"[一-鿿]", s):
                hs = re.findall(r"[一-鿿]", s)
                sm = [x for x in hs if s2t.convert(x) != x and not b5(x)]
                c = ("han_simp_jis" if all(jis(x) for x in sm) else "han_simp") if sm else ("han_trad" if any(t2s.convert(x) != x for x in hs) else "han_shared")
            elif re.search(r"[À-ɏḀ-ỿ]", s): c = "latin_acc"
            elif re.fullmatch(r"\s?[a-z]{3,}", s): c = "ascii_lower"
            elif re.search(r"[A-Za-z]", s): c = "ascii_other"
        cls[t] = CLS.index(c)
    return cls


def lm_head(model_dir, dev="cuda"):
    from safetensors import safe_open
    idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
    k = [n for n in idx if n.endswith("lm_head.weight")][0]
    with safe_open(f"{model_dir}/{idx[k]}", "pt", device="cpu") as f:
        return f.get_tensor(k).to(dev, torch.bfloat16)


def gate(p, t0, t1):
    """the confidence gate g: 0 below a top probability of t0, 1 above t1, linear between"""
    return ((p.max(-1, keepdim=True).values - t0) / (t1 - t0)).clamp(0, 1)


def agree_table(A):
    """A [V, K] depends only on the token's script class: its distinct rows U [C, K], and each token's row index"""
    U, inv = torch.unique(A, dim=0, return_inverse=True)
    return U, inv


def correction_parts(p, A, U, inv, rho):
    """the two corrections the v4 gate blends, per row of p [N, K]:
      full   = A·p, the v3c correction
      agreed = for each token, the mildest penalty among the plausible languages (p_k >= rho, the top one always);
               0 for a script no probe language uses (an unknown language's own script)"""
    full = p @ A.t()
    pm = p.amax(-1, keepdim=True)
    S = p >= torch.clamp(pm, max=rho)
    m = (U[None] + torch.where(S, 0.0, float("-inf"))[:, None, :]).amax(-1)        # [N, C]
    m = torch.where(U.amax(-1)[None] >= 0, m, torch.zeros_like(m))
    return full, m[:, inv]


def gated_correction(p, d, U=None, inv=None):
    """the correction a file applies: v3c files A·p; v4 files g·A·p + (1-g)·agreed with
    g = clamp((max p - t0) / (t1 - t0), 0, 1)"""
    A = d["A"].to(p.dtype).to(p.device)
    if "gate_t0" not in d: return d["beta"] * (p @ A.t())
    if U is None: U, inv = agree_table(A)
    full, agreed = correction_parts(p, A, U, inv, d["gate_rho"])
    g = gate(p, d["gate_t0"], d["gate_t1"])
    return d["beta"] * (g * full + (1 - g) * agreed)
