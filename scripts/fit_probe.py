import os
from config import MODEL_DIR, WORK_DIR
import json, torch, base64, re, opencc, sys
from safetensors import safe_open
dev="cuda"; torch.manual_seed(0)
# captures to fit on: v3c used hcap_ds3.pt alone; v4 adds the six new languages:
#   LANGFIX_HCAP=hcap_ds3.pt,hcap_v4new.pt
from hcap_util import load_hcap
H,Y,L,langs=load_hcap(os.environ.get("LANGFIX_HCAP","hcap_ds3.pt").split(",")); K=len(langs)
M=MODEL_DIR; V=248320
idx=json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]; k=[n for n in idx if n.endswith("lm_head.weight")][0]
with safe_open(f"{M}/{idx[k]}","pt",device="cpu") as f: W=f.get_tensor(k).to(dev,torch.bfloat16)
tr=torch.zeros(len(L),dtype=torch.bool)
for i in range(K):
    ids=(L==i).nonzero().squeeze(1); tr[ids[:int(len(ids)*0.8)]]=True
te=~tr
# 探針（類別平衡）
mu=H[tr].float().mean(0).to(dev); sd=H[tr].float().std(0).to(dev)+1e-4
cnt=torch.bincount(L[tr],minlength=K).float(); wcls=(cnt.sum()/(K*cnt.clamp_min(1))).to(dev)
lin=torch.nn.Linear(2048,K).to(dev); opt=torch.optim.Adam(lin.parameters(),lr=3e-3,weight_decay=1e-4)
trI=tr.nonzero().squeeze(1)
for ep in range(500):
    s=trI[torch.randint(len(trI),(32768,))]
    x=((H[s].to(dev).float()-mu)/sd); loss=torch.nn.functional.cross_entropy(lin(x),L[s].to(dev),weight=wcls); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    teI=te.nonzero().squeeze(1); pr=torch.cat([lin((H[c].to(dev).float()-mu)/sd).argmax(1).cpu() for c in teI.split(20000)])
    print("探針驗證準確率",round((pr==L[te]).float().mean().item(),4))
    print("  "+" ".join(f"{l}:{(pr[L[te]==i]==i).float().mean().item():.3f}" for i,l in enumerate(langs)))
D=(lin.weight.detach()/sd); b=lin.bias.detach()-(D@mu)
# 文字類別
s2t=opencc.OpenCC("s2t"); t2s=opencc.OpenCC("t2s")
def b5(c):
    try: x=c.encode("cp950"); return 0xA440<=(x[0]<<8|x[1])<=0xC67E
    except: return False
CLS=["neutral","han_simp","han_trad","han_shared","kana","hangul","thai","cyr","greek","arabic","hebrew","deva","beng","other_script","ascii_lower","ascii_other","latin_acc"]
RX=[("kana",r"[぀-ヿ]"),("hangul",r"[가-힯ᄀ-ᇿ]"),("thai",r"[฀-๿]"),("cyr",r"[Ѐ-ӿ]"),("greek",r"[Ͱ-Ͽ]"),("arabic",r"[؀-ۿݐ-ݿ]"),("hebrew",r"[֐-׿]"),("deva",r"[ऀ-ॿ]"),("beng",r"[ঀ-৿]"),("other_script",r"[਀-෿ༀ-႟Ⴀ-ჿក-៿԰-֏຀-໿]")]
cls=torch.zeros(V,dtype=torch.long)
for l in open(f"{M}/tiktoken.model"):
    bb,r=l.split(); t=int(r)
    try: s=base64.b64decode(bb).decode("utf-8")
    except UnicodeDecodeError: continue
    c="neutral"
    for nm,rx in RX:
        if re.search(rx,s): c=nm; break
    else:
        if re.search(r"[一-鿿]",s):
            hs=re.findall(r"[一-鿿]",s)
            c="han_simp" if any(s2t.convert(x)!=x and not b5(x) for x in hs) else ("han_trad" if any(t2s.convert(x)!=x for x in hs) else "han_shared")
        elif re.search(r"[À-ɏḀ-ỿ]",s): c="latin_acc"
        elif re.fullmatch(r"\s?[a-z]{3,}",s): c="ascii_lower"
        elif re.search(r"[A-Za-z]",s): c="ascii_other"
    cls[t]=CLS.index(c)
U=torch.zeros(K,len(CLS))
for i in range(K):
    U[i]=torch.bincount(cls[Y[L==i]],minlength=len(CLS)).float(); U[i]/=U[i].sum()
eps=1e-4; FLOOR=float(sys.argv[1]) if len(sys.argv)>1 else -5.0
Acls=torch.log(U+eps)-torch.log(U.max(0,keepdim=True).values+eps); Acls[:,0]=0
floor=torch.full((len(CLS),),FLOOR)
for c,v in [("ascii_lower",-3),("ascii_other",-2),("latin_acc",-3)]: floor[CLS.index(c)]=v
Acls=torch.maximum(Acls,floor[None,:])
A=Acls[:,cls].t().contiguous().float()
torch.save({"D":D.float().cpu(),"b":b.float().cpu(),"A":A,"beta":1.0,"langs":langs},os.path.join(WORK_DIR,"langfix_probe.pt"))
# 離線評估：NLL 變化 / 非本語言文字類別的機率質量
own={i:set(c for c in range(len(CLS)) if U[i,c]>0.002) for i in range(K)}
clsd=cls.to(dev); Ad=A.to(dev); Dd=D.float(); bd=b.float()
print(f"{'lang':8s} {'NLL變化':>8s} {'KL':>6s} {'外語質量':>12s}")
for beta in [1.0]:
    for i,l in enumerate(langs):
        m=(te&(L==i)).nonzero().squeeze(1)[:4000]
        if len(m)==0: continue
        foreign=torch.ones(len(CLS),dtype=torch.bool); foreign[list(own[i])]=False; foreign[0]=False; fm_mask=foreign.to(dev)[clsd]
        acc=torch.zeros(5,dtype=torch.float64)
        for c in m.split(1000):
            h=H[c].to(dev); y=Y[c].to(dev)
            with torch.no_grad():
                lp0=(h@W.t()).float().log_softmax(-1); p=torch.softmax(h.float()@Dd.t()+bd,-1); lp1=(lp0+beta*(p@Ad.t())).log_softmax(-1)
                acc+=torch.tensor([-lp0.gather(1,y[:,None]).sum().item(),-lp1.gather(1,y[:,None]).sum().item(),(lp0.exp()*(lp0-lp1)).sum().item(),lp1.exp()[:,fm_mask].sum().item(),lp0.exp()[:,fm_mask].sum().item()],dtype=torch.float64)
        n0,n1,kl,f1,f0=(acc/len(m)).tolist()
        print(f"{l:8s} {(n1-n0)/n0*100:+7.1f}% {kl:6.3f}   {f0*100:5.2f}%→{f1*100:5.2f}%")
