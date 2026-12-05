import os
from config import MODEL_DIR
import json, base64, re, collections, torch
from safetensors import safe_open
M=MODEL_DIR
idx=json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]
k=[n for n in idx if n.endswith("lm_head.weight")][0]
with safe_open(f"{M}/{idx[k]}","pt",device="cpu") as f: W=f.get_tensor(k).float()
print(k, tuple(W.shape), W.dtype)
V={}
for l in open(f"{M}/tiktoken.model"):
    b,r=l.split(); V[int(r)]=base64.b64decode(b)
S=[("漢字",r"[一-鿿]"),("假名",r"[぀-ヿ]"),("韓文",r"[가-힯]"),("泰文",r"[฀-๿]"),("西里爾",r"[Ѐ-ӿ]"),("希臘",r"[Ͱ-Ͽ]"),("阿拉伯",r"[؀-ۿ]"),("拉丁含變音",r"[À-ɏ]"),("ASCII字母",r"^\s?[A-Za-z]+$")]
g=collections.defaultdict(list)
for t,b in V.items():
    if t>=W.shape[0]: continue
    try: s=b.decode()
    except: continue
    for name,p in S:
        if re.search(p,s): g[name].append(t); break
n=W.norm(dim=1)
print("全部 token 平均長度 %.4f" % n.mean())
for name,_ in S:
    ids=torch.tensor(g[name]); x=n[ids]
    print(f"{name:8s} token數 {len(ids):6d}  平均長度 {x.mean():.4f}  中位數 {x.median():.4f}")
