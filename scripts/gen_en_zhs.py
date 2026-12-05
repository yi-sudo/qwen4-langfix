import os
from config import SERVED_MODEL, SGLANG_URL
import asyncio, aiohttp, json, opencc
URL=SGLANG_URL+"/v1/chat/completions"; M=SERVED_MODEL
t2s=opencc.OpenCC("t2s")
from leak_eval import Q
Q["en"]=["Why is the sky blue? About 120 words.","Recommend a weekend trip in the US, about 120 words.","How do I make good coffee at home? About 120 words.","Explain to a child why it rains, about 120 words.","Write a short thank-you letter to a colleague.","Give me tips for better sleep, about 120 words.","Describe autumn in a city in about 120 words.","How can I save money on groceries? About 120 words.","What is inflation? Explain simply, about 120 words.","Write a short story about a cat, about 150 words."]
Q["zhs"]=[t2s.convert(q).replace("台湾","中国") for q in Q["zh"]]
async def one(s,lang,q,i,k,sem):
    async with sem:
        b={"model":M,"messages":[{"role":"user","content":q}],"max_tokens":900,"temperature":0.7,"top_p":0.8,"top_k":20,"chat_template_kwargs":{"enable_thinking":False},"seed":5000+i*10+k}
        async with s.post(URL,json=b) as r: d=await r.json()
    return {"lang":lang,"prompt":q,"text":d["choices"][0]["message"]["content"]}
async def main():
    sem=asyncio.Semaphore(20)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        res=await asyncio.gather(*[one(s,l,q,i,k,sem) for l in ("en","zhs") for i,q in enumerate(Q[l]) for k in range(15)])
    json.dump(res,open("gen_en_zhs.json","w"),ensure_ascii=False); print(len(res))
asyncio.run(main())
