"""Drop the sentences that leak and keep (lang, prompt, text) for the probe (step 4).

  python build_ds_multi.py                                   v3c: lang_ds.json + gen_multi.json -> lang_ds3.json
  python build_ds_multi.py lang_ds_v4new.json - gen_v4new.json   v4: the added languages only (no base file)
  python build_ds_multi.py lang_ds_cal.json - gen_cal.json       v4: held-out languages for the gate
"""
import os, sys
import json, re, collections, opencc
s2tw=opencc.OpenCC("s2tw"); t2s=opencc.OpenCC("t2s")
SC={"han":r"[一-鿿]","kana":r"[぀-ヿ]","hangul":r"[가-힯ᄀ-ᇿ]","thai":r"[฀-๿]","cyr":r"[Ѐ-ӿ]","greek":r"[Ͱ-Ͽ]","arabic":r"[؀-ۿݐ-ݿ]","hebrew":r"[֐-׿]","deva":r"[ऀ-ॿ]","beng":r"[ঀ-৿]"}
ALLOW={"ru":{"cyr"},"uk":{"cyr"},"el":{"greek"},"ar":{"arabic"},"fa":{"arabic"},"he":{"hebrew"},"hi":{"deva"},"bn":{"beng"},"th":{"thai"},"ko":{"hangul"},"ja":{"kana","han"},"zh_hant":{"han"},"zh_hans":{"han"}}
LATIN={"en","de","es","fr","it","pt","nl","pl","tr","vi","id",
       "hu","cs","sk","ro","fi","hr",          # v4
       "sv","sl","lt","lv","ca"}               # held-out (gate calibration only)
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
if __name__=="__main__":
    out=sys.argv[1] if len(sys.argv)>1 else "lang_ds3.json"
    base=sys.argv[2] if len(sys.argv)>2 else "lang_ds.json"
    gens=sys.argv[3:] or ["gen_multi.json"]
    ds=[tuple(x) for x in json.load(open(base))] if base!="-" else []
    for g in gens:
        for x in json.load(open(g)):
            c=clean(x["lang"],x["text"])
            if len(c)>60: ds.append((x["lang"],x["prompt"],c))
    print(collections.Counter(l for l,_,_ in ds))
    json.dump(ds,open(out,"w"),ensure_ascii=False)
