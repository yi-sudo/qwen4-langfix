import os
from config import MODEL_DIR
import json, base64, re, collections, torch
from safetensors import safe_open
# Qwen4
M=MODEL_DIR
idx=json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]
k=[n for n in idx if n.endswith("lm_head.weight")][0]
with safe_open(f"{M}/{idx[k]}","pt",device="cpu") as f: W4=f.get_tensor(k).float()
V4={}
for l in open(f"{M}/tiktoken.model"):
    b,r=l.split(); V4[int(r)]=base64.b64decode(b).decode("utf-8","replace")
# Qwen3.6 (GPT2 byte-level vocab.json)
with safe_open(os.environ["Q36_LMHEAD_SHARD"],"pt",device="cpu") as f: W3=f.get_tensor("lm_head.weight").float()
bs=list(range(ord("!"),ord("~")+1))+list(range(ord("¡"),ord("¬")+1))+list(range(ord("®"),ord("ÿ")+1)); cs=bs[:]; n=0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256+n); n+=1
dec={chr(c):b for b,c in zip(bs,cs)}
V3={i:bytes(dec[ch] for ch in t).decode("utf-8","replace") for t,i in json.load(open(os.environ["Q36_VOCAB"])).items()}
S=[("漢字",r"[一-鿿]"),("假名",r"[぀-ヿ]"),("韓文",r"[가-힯]"),("泰文",r"[฀-๿]"),("西里爾",r"[Ѐ-ӿ]"),("希臘",r"[Ͱ-Ͽ]"),("阿拉伯",r"[؀-ۿ]"),("拉丁含變音",r"[À-ɏ]"),("ASCII字母",r"^\s?[A-Za-z]+$")]
def grp(V,W):
    g=collections.defaultdict(list)
    for t,s in V.items():
        if t>=W.shape[0] or "�" in s: continue
        for name,p in S:
            if re.search(p,s): g[name].append(t); break
    n=W.norm(dim=1); return {nm:(len(g[nm]), n[torch.tensor(g[nm])].mean().item()) for nm,_ in S}, n.mean().item()
r4,m4=grp(V4,W4); r3,m3=grp(V3,W3)
print(f"{'文字':8s} {'Qwen3.6 長度':>12s} {'相對漢字':>8s} | {'Qwen4 長度':>10s} {'相對漢字':>8s}")
for nm,_ in S:
    print(f"{nm:8s} {r3[nm][1]:12.4f} {r3[nm][1]/r3['漢字'][1]*100:7.0f}% | {r4[nm][1]:10.4f} {r4[nm][1]/r4['漢字'][1]*100:7.0f}%   (token {r3[nm][0]}/{r4[nm][0]})")
print("全體平均", round(m3,4), round(m4,4))
same=sum(1 for i in range(min(len(V3),len(V4))) if V3.get(i)==V4.get(i)); print("兩版 token 對應相同的數量", same)
cos=torch.nn.functional.cosine_similarity(W3,W4,dim=1)
print("逐行方向相似度（Qwen3.6 vs Qwen4） 平均 %.3f 中位數 %.3f 最小 %.3f" % (cos.mean(),cos.median(),cos.min()))
# 用 Procrustes 看是不是只差一個旋轉
U,_,Vt=torch.linalg.svd(W3[:50000].T@W4[:50000],full_matrices=False); R=U@Vt
cr=torch.nn.functional.cosine_similarity(W3@R,W4,dim=1); print("對齊旋轉後相似度 平均 %.3f" % cr.mean())
