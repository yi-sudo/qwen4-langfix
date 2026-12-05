import os
from config import SERVED_MODEL, SGLANG_URL
import asyncio, aiohttp, json
URL=SGLANG_URL+"/v1/chat/completions"; M=SERVED_MODEL
LANGS={"en":"English","de":"German","es":"Spanish","fr":"French","it":"Italian","pt":"Portuguese","nl":"Dutch","pl":"Polish","tr":"Turkish","vi":"Vietnamese","id":"Indonesian","ru":"Russian","uk":"Ukrainian","el":"Greek","ar":"Arabic","he":"Hebrew","fa":"Persian","hi":"Hindi","bn":"Bengali","th":"Thai","ko":"Korean","ja":"Japanese","zh_hant":"Traditional Chinese (Taiwan)","zh_hans":"Simplified Chinese"}
TOPICS=["why the sky is blue","a weekend trip recommendation","how to make good coffee at home","why it rains (for a child)","a thank-you note to a colleague","tips for better sleep","autumn in a city","saving money on groceries","what inflation is","a short story about a cat","how to start running","the history of tea","a rainy day at home","learning a new language","how smartphones changed daily life","a visit to a local market","cooking a simple soup","why exercise matters","a letter to an old friend","the importance of trees"]
async def one(s,l,name,topic,i,sem):
    q=f"Write about {topic} in {name}, about 120 words. Write only in {name}."
    async with sem:
        b={"model":M,"messages":[{"role":"user","content":q}],"max_tokens":700,"temperature":0.7,"top_p":0.8,"top_k":20,"chat_template_kwargs":{"enable_thinking":False},"seed":9000+i}
        async with s.post(URL,json=b) as r: d=await r.json()
    return {"lang":l,"prompt":q,"text":d["choices"][0]["message"]["content"] or ""}
async def main():
    sem=asyncio.Semaphore(32)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        res=await asyncio.gather(*[one(s,l,n,t,i,sem) for l,n in LANGS.items() for i,t in enumerate(TOPICS)])
    json.dump(res,open("gen_multi.json","w"),ensure_ascii=False); print(len(res))
asyncio.run(main())
