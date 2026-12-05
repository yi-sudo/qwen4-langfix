import os
import json, re, collections, opencc
s2tw=opencc.OpenCC("s2tw"); t2s=opencc.OpenCC("t2s")
SC={"han":r"[一-鿿]","kana":r"[぀-ヿ]","hangul":r"[가-힯ᄀ-ᇿ]","thai":r"[฀-๿]","cyr":r"[Ѐ-ӿ]","greek":r"[Ͱ-Ͽ]","arabic":r"[؀-ۿݐ-ݿ]","hebrew":r"[֐-׿]","deva":r"[ऀ-ॿ]","beng":r"[ঀ-৿]"}
ALLOW={"ru":{"cyr"},"uk":{"cyr"},"el":{"greek"},"ar":{"arabic"},"fa":{"arabic"},"he":{"hebrew"},"hi":{"deva"},"bn":{"beng"},"th":{"thai"},"ko":{"hangul"},"ja":{"kana","han"},"zh_hant":{"han"},"zh_hans":{"han"}}
LATIN={"en","de","es","fr","it","pt","nl","pl","tr","vi","id"}
EN=re.compile(r"(?<![A-Za-z])[a-z]{3,}(?![A-Za-z])")
def bad(lang,p):
    allow=ALLOW.get(lang,set())
    for k,r in SC.items():
        if k not in allow and re.search(r,p): return True
    if lang not in LATIN and EN.search(re.sub(r"`[^`]*`","",p)): return True
    return False
def clean(lang,t):
    if lang=="zh_hant": t=s2tw.convert(t)
    if lang=="zh_hans": t=t2s.convert(t)
    return "".join(p for p in re.split(r"(?<=[。！？.!?؟।\n])",t) if not bad(lang,p)).strip()
ds=[tuple(x) for x in json.load(open("lang_ds.json"))]
for x in json.load(open("gen_multi.json")):
    c=clean(x["lang"],x["text"])
    if len(c)>60: ds.append((x["lang"],x["prompt"],c))
print(collections.Counter(l for l,_,_ in ds))
json.dump(ds,open("lang_ds3.json","w"),ensure_ascii=False)
