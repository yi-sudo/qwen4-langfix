"""Trace the probe token by token over one existing answer (issue #2 check).

  python probe_trace.py ANSWERS.json TEST IDX LANGFIX.pt [LANGFIX.pt ...]
    ANSWERS.json  e.g. results/community_fix.json; TEST is its "test" field (hungarian), IDX the index within that test
Needs the server started in capture mode (LANGFIX_CAPTURE=1, see collect_h.py). The answer is fed back as a prompt; the
correction changes only logits, so the hidden states equal those during generation. For every line of the answer it
prints the probe's top languages, the mean top probability, the confidence gate g (v4 files) and the shift the
correction gives an accented token ("ő"), and counts the positions where the correction turns the model's top token
from an accented one into a plain one.
"""
import os, sys, json, re, collections
import torch, requests
from transformers import AutoTokenizer
from config import CAPTURE_FILE, MODEL_DIR, SGLANG_URL
from hcap_util import gate, gated_correction

src, test, idx = sys.argv[1], sys.argv[2], int(sys.argv[3])
files = sys.argv[4:]
rows = [r for r in json.load(open(src)) if r.get("test", r.get("lang")) == test]
r = rows[idx]; q, text = r["q"] if "q" in r else r["prompt"], r["text"]
tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
def ids_for(msgs, gen):
    x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=gen, enable_thinking=False)
    return list(x["input_ids"] if isinstance(x, dict) else x)
pre = ids_for([{"role": "user", "content": q}], True)
full = ids_for([{"role": "user", "content": q}, {"role": "assistant", "content": text}], False)
ctoks = tok.encode(text, add_special_tokens=False)
st = len(pre)
while full[st:st + 3] != ctoks[:3]: st += 1
en = st + len(ctoks)
if os.path.exists(CAPTURE_FILE): os.remove(CAPTURE_FILE)
requests.post(SGLANG_URL + "/generate", json={"input_ids": full[:en], "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                                     "return_logprob": True, "logprob_start_len": 0}).json()   # all rows reach lm_head
h = torch.load(CAPTURE_FILE).float()
assert h.shape[0] == en, (h.shape, en)
H = h[st - 1:en - 1]                    # row j predicts content token j
acc_tok = tok.encode("ő", add_special_tokens=False)[0]
pieces = [tok.decode([t]) for t in ctoks]
out = {"q": q, "files": {}}
# lm_head, to see where the correction changes the top choice (CPU, float32)
from safetensors import safe_open
idx_ = json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))["weight_map"]; k_ = [n for n in idx_ if n.endswith("lm_head.weight")][0]
with safe_open(f"{MODEL_DIR}/{idx_[k_]}", "pt", device="cpu") as fh: W = fh.get_tensor(k_).float()
base = torch.cat([H[i:i + 64] @ W.t() for i in range(0, len(H), 64)])
vocab_acc = torch.tensor([bool(re.search(r"[À-ɏḀ-ỿ]", tok.decode([t]))) for t in range(W.shape[0])])
for f in files:
    d = torch.load(f, map_location="cpu"); langs = d["langs"]
    p = torch.softmax(H @ d["D"].float().t() + d["b"].float(), -1)
    pm = p.max(-1).values
    g = torch.ones_like(pm)
    if "gate_t0" in d: g = gate(p, d["gate_t0"], d["gate_t1"]).squeeze(1)
    c = gated_correction(p, d)
    acc_shift = c[:, acc_tok]
    corr = base + c
    t0_, t1_ = base.argmax(-1), corr.argmax(-1)
    flips = [(j, pieces[j], tok.decode([t0_[j].item()]), tok.decode([t1_[j].item()])) for j in range(len(H))
             if vocab_acc[t0_[j]] and not vocab_acc[t1_[j]]]
    print(f"===== {os.path.basename(f)}  ({len(langs)} languages{', gate %.2f..%.2f' % (d['gate_t0'], d['gate_t1']) if 'gate_t0' in d else ''})")
    lines, cur = [], []
    for j, s in enumerate(pieces):
        cur.append(j)
        if "\n" in s: lines.append(cur); cur = []
    if cur: lines.append(cur)
    per = []
    for ln in lines:
        s = "".join(pieces[j] for j in ln).strip()
        if not s: continue
        mp = p[ln].mean(0); top = mp.topk(3)
        row = {"text": s[:70], "top": [(langs[i], round(v, 3)) for v, i in zip(top.values.tolist(), top.indices.tolist())],
               "pmax": round(pm[ln].mean().item(), 3), "gate": round(g[ln].mean().item(), 3), "acc_shift": round(acc_shift[ln].mean().item(), 2)}
        per.append(row)
        print(f"{row['pmax']:.2f} g={row['gate']:.2f} ő{row['acc_shift']:+6.2f} {' '.join(f'{l}:{v:.2f}' for l, v in row['top'])}  | {row['text']}")
    am = collections.Counter(langs[i] for i in p.argmax(-1).tolist())
    print("argmax over all tokens:", am.most_common(6))
    print(f"positions where the model's top token has a diacritic and the corrected top token has none: {len(flips)}"
          f" of {len(H)}; first: {flips[:8]}")
    out["files"][os.path.basename(f)] = {"lines": per, "argmax": am.most_common(10), "acc_to_plain_flips": len(flips),
                                          "flips": flips[:40], "n_tokens": len(H)}
json.dump(out, open(f"trace_{test}_{idx}.json", "w"), ensure_ascii=False, indent=1)
