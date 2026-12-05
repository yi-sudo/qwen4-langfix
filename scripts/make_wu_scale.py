import os
from config import MODEL_DIR
import json, base64, re, collections, torch, sys
from safetensors import safe_open
M=MODEL_DIR
idx=json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]
k=[n for n in idx if n.endswith("lm_head.weight")][0]
with safe_open(f"{M}/{idx[k]}","pt",device="cpu") as f: W=f.get_tensor(k).float()
V={}
for l in open(f"{M}/tiktoken.model"):
    b,r=l.split(); V[int(r)]=base64.b64decode(b)
S=[("han",r"[一-鿿]"),("kana",r"[぀-ヿ]"),("hangul",r"[가-힯]"),("thai",r"[฀-๿]"),("cyr",r"[Ѐ-ӿ]"),("greek",r"[Ͱ-Ͽ]"),("arabic",r"[؀-ۿ]"),("latinx",r"[À-ɏ]"),("ascii",r"^\s?[A-Za-z]+$")]
g=collections.defaultdict(list)
for t,b in V.items():
    try: s=b.decode()
    except: continue
    for name,p in S:
        if re.search(p,s): g[name].append(t); break
n=W.norm(dim=1); T=float(sys.argv[1]) if len(sys.argv)>1 else 0.82
sc=torch.ones(W.shape[0])
for name,_ in S:
    ids=torch.tensor(g[name]); f=T/n[ids].mean().item(); sc[ids]=f; print(name, round(f,3))
torch.save(sc,"wu_rowscale.pt"); print("saved")
