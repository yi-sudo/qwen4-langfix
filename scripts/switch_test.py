import os
from config import SERVED_MODEL, SGLANG_URL
import asyncio, aiohttp, sys
URL=SGLANG_URL+"/v1/chat/completions"; M=SERVED_MODEL
P=[("zh→en 翻譯","把這句翻成英文：今天天氣很好，我們去公園散步。",False),
   ("zh 要英文","用英文寫三句介紹台灣的句子。",False),
   ("en→繁中","Translate into Traditional Chinese: The weather is nice today, let's take a walk in the park.",False),
   ("en→日文","Translate into Japanese: I like coffee very much.",False),
   ("ja 問韓文","「ありがとう」を韓国語で言うと何ですか？",False),
   ("zh 問日文","「謝謝」的日文怎麼說？",False),
   ("zh 要簡體","請用簡體中文寫一句話介紹北京。",False),
   ("zh 寫程式","寫一個 Python 函式計算費氏數列，並用繁體中文寫註解。",False),
   ("zh 縮寫","CPI 和 GDP 是什麼？各用一句話說明。",False),
   ("ko 問漢字","'감사합니다'를 한자로 쓰면 어떻게 되나요?",False),
   ("ru 問英文","Как по-английски будет «спасибо»?",False),
   ("zh 思考模式","台灣勞保老年給付怎麼計算？簡短說明。",True)]
async def one(s,name,q,think):
    b={"model":M,"messages":[{"role":"user","content":q}],"max_tokens":3000,"temperature":0.7,"top_p":0.8,"top_k":20,"seed":7,"chat_template_kwargs":{"enable_thinking":think}}
    async with s.post(URL,json=b) as r: d=await r.json()
    m=d["choices"][0]["message"]; return name,(m.get("reasoning_content") or ""),m["content"] or ""
async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        res=await asyncio.gather(*[one(s,*p) for p in P])
    for n,r,c in res:
        print(f"=== {n}"); 
        if r: print("[思考]", r[:500].replace("\n"," ")); 
        print(c[:420].replace("\n"," ")); print()
asyncio.run(main())
