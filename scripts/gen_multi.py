"""Generate model-written text per language with the correction off (step 3).

  python gen_multi.py                                   the 24 v3c languages x 20 topics -> gen_multi.json (as in v3c)
  python gen_multi.py gen_v4new.json hu,cs,sk,ro,fi,hr 2   v4: the six added languages, 30 topics x 2 rounds
  python gen_multi.py gen_cal.json sv,sl,lt,lv,ca,ka 1     v4: held-out languages, only to calibrate the gate (fit_gate.py)
"""
import os, sys
from config import SERVED_MODEL, SGLANG_URL
import asyncio, aiohttp, json
URL=SGLANG_URL+"/v1/chat/completions"; M=SERVED_MODEL
LANGS={"en":"English","de":"German","es":"Spanish","fr":"French","it":"Italian","pt":"Portuguese","nl":"Dutch","pl":"Polish","tr":"Turkish","vi":"Vietnamese","id":"Indonesian","ru":"Russian","uk":"Ukrainian","el":"Greek","ar":"Arabic","he":"Hebrew","fa":"Persian","hi":"Hindi","bn":"Bengali","th":"Thai","ko":"Korean","ja":"Japanese","zh_hant":"Traditional Chinese (Taiwan)","zh_hans":"Simplified Chinese",
       # v4: Latin-script languages with diacritics (issue #2)
       "hu":"Hungarian","cs":"Czech","sk":"Slovak","ro":"Romanian","fi":"Finnish","hr":"Croatian"}
# never in the probe: text in these languages only calibrates the confidence gate
HELDOUT={"sv":"Swedish","sl":"Slovenian","lt":"Lithuanian","lv":"Latvian","ca":"Catalan","ka":"Georgian"}
TOPICS=["why the sky is blue","a weekend trip recommendation","how to make good coffee at home","why it rains (for a child)","a thank-you note to a colleague","tips for better sleep","autumn in a city","saving money on groceries","what inflation is","a short story about a cat","how to start running","the history of tea","a rainy day at home","learning a new language","how smartphones changed daily life","a visit to a local market","cooking a simple soup","why exercise matters","a letter to an old friend","the importance of trees"]
# v4: office writing, the kind of text where issue #2 happened (none of these is an evaluation prompt)
BUSINESS=["a formal email apologizing to a customer for a late invoice","a short offer for a website redesign service","an invitation to a company summer picnic","a job advertisement for a warehouse worker","the minutes of a team meeting about next year's budget","a letter to a landlord about a broken heating system","a product description of a reusable water bottle","an email to colleagues about new parking rules","a complaint to an airline about lost luggage","a short 'about us' text for a small flower shop"]
OUT=sys.argv[1] if len(sys.argv)>1 else "gen_multi.json"
SEL=sys.argv[2].split(",") if len(sys.argv)>2 else None
ROUNDS=int(sys.argv[3]) if len(sys.argv)>3 else 1
NAMES=dict(LANGS,**HELDOUT)
def prompts(l):
    name=NAMES[l]
    out=[(f"Write about {t} in {name}, about 120 words. Write only in {name}.",i) for i,t in enumerate(TOPICS)]
    if SEL: out+=[(f"Write {t} in {name}, about 120 words. Write only in {name}.",100+i) for i,t in enumerate(BUSINESS)]
    return out
async def one(s,l,q,i,sem):
    async with sem:
        b={"model":M,"messages":[{"role":"user","content":q}],"max_tokens":700,"temperature":0.7,"top_p":0.8,"top_k":20,"chat_template_kwargs":{"enable_thinking":False},"seed":9000+i}
        async with s.post(URL,json=b) as r: d=await r.json()
    return {"lang":l,"prompt":q,"text":d["choices"][0]["message"]["content"] or ""}
async def main():
    sem=asyncio.Semaphore(16)
    langs=SEL or list(LANGS)[:24]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        res=await asyncio.gather(*[one(s,l,q,i+1000*r,sem) for l in langs for q,i in prompts(l) for r in range(ROUNDS)])
    json.dump(res,open(OUT,"w"),ensure_ascii=False); print(OUT,len(res))
asyncio.run(main())
