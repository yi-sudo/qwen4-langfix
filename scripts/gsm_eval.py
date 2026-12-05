import os
from config import SERVED_MODEL, SGLANG_URL
import asyncio, aiohttp, json, re, sys
URL=SGLANG_URL+"/v1/chat/completions"; M=SERVED_MODEL; TAG=sys.argv[1]
qs=[json.loads(l) for l in open("gsm8k_test.jsonl")][:200]
async def one(s,x,sem):
    async with sem:
        b={"model":M,"messages":[{"role":"user","content":x["question"]+"\nGive the final answer after '####'."}],"max_tokens":1500,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
        async with s.post(URL,json=b) as r: d=await r.json()
    out=d["choices"][0]["message"]["content"] or ""; gold=x["answer"].split("####")[-1].strip().replace(",","")
    m=re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)",out) or re.findall(r"(-?\d[\d,]*\.?\d*)",out)
    pred=m[-1].replace(",","").rstrip(".") if m else ""
    try: return float(pred)==float(gold)
    except: return False
async def main():
    sem=asyncio.Semaphore(20)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        r=await asyncio.gather(*[one(s,x,sem) for x in qs])
    print(f"[{TAG}] GSM8K {sum(r)}/{len(r)}")
asyncio.run(main())
