import os
from config import SERVED_MODEL, SGLANG_URL
import asyncio, aiohttp, json, sys, re, collections
from build_ds_multi import bad, SC, ALLOW, LATIN
URL=SGLANG_URL+"/v1/chat/completions"; M=SERVED_MODEL; TAG=sys.argv[1]
LANGS={"fr":"French","vi":"Vietnamese","hi":"Hindi","ar":"Arabic","el":"Greek","he":"Hebrew","uk":"Ukrainian","tr":"Turkish"}
TOPICS=["a morning routine","the ocean","a favorite holiday","how bread is made","a walk in the mountains"]
async def one(s,l,n,t,k,sem):
    q=f"Write about {t} in {n}, about 120 words. Write only in {n}."
    async with sem:
        b={"model":M,"messages":[{"role":"user","content":q}],"max_tokens":700,"temperature":0.7,"top_p":0.8,"top_k":20,"chat_template_kwargs":{"enable_thinking":False},"seed":300+k}
        async with s.post(URL,json=b) as r: d=await r.json()
    return l,d["choices"][0]["message"]["content"] or ""
async def main():
    sem=asyncio.Semaphore(20)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        res=await asyncio.gather(*[one(s,l,n,t,k,sem) for l,n in LANGS.items() for t in TOPICS for k in (0,1)])
    agg=collections.defaultdict(lambda:[0,0,[]])
    for l,t in res:
        segs=[p for p in re.split(r"(?<=[.!?؟।\n])",t) if bad(l,p)]
        a=agg[l]; a[0]+=1; a[1]+=bool(segs); a[2]+=[x.strip()[:70] for x in segs[:1]]
    print(f"[{TAG}]")
    for l in LANGS: a=agg[l]; print(f"  {l}: {a[1]}/{a[0]}  例: {a[2][:2]}")
    print("  合計", sum(a[1] for a in agg.values()), "/", len(res))
asyncio.run(main())
