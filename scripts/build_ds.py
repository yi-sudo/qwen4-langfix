import os
# 整理 9 種語言的乾淨文本：(lang, prompt, text)
import json, re, opencc
from leak_eval import Q, leaks
s2tw=opencc.OpenCC("s2tw"); t2s=opencc.OpenCC("t2s")
ds=[]
def clean(lang,text):
    parts=re.split(r"(?<=[。！？.!?\n])",text); keep=[p for p in parts if not leaks(lang,p)]
    return "".join(keep).strip()
import sys, glob
# inputs: leak_eval.py outputs (any runs; leaking sentences are dropped). Default: every leak_*.json here.
for f in sys.argv[1:] or sorted(glob.glob("leak_*.json")):
    d=json.load(open(f)); per=collections_len=None
    langs=list(Q.keys())
    for j,x in enumerate(d):
        l=x["lang"]; i=(j%30)//3; q=Q[l][i]; t=x["text"]
        if l=="zh":
            zt=s2tw.convert(t); zt=clean("zh",zt)
            if len(zt)>80: ds.append(("zh_hant",q,zt)); ds.append(("zh_hans",t2s.convert(q),t2s.convert(zt)))
        else:
            c=clean(l,t)
            if len(c)>80: ds.append((l,q,c))
for x in json.load(open("gen_en_zhs.json")):
    t=x["text"]
    if x["lang"]=="en":
        c="".join(p for p in re.split(r"(?<=[.!?\n])",t) if not re.search(r"[^\x00-\x7f’‘“”–—…°é]",p)).strip()
        if len(c)>80: ds.append(("en",x["prompt"],c))
    else:
        c=t2s.convert(t)
        if len(c)>80: ds.append(("zh_hans",x["prompt"],c))
import collections; print(collections.Counter(l for l,_,_ in ds))
json.dump(ds,open("lang_ds.json","w"),ensure_ascii=False)
