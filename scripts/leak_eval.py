import os
from config import SERVED_MODEL, SGLANG_URL
import re, asyncio, aiohttp, json, sys, time, collections, opencc
URL=SGLANG_URL+"/v1/chat/completions"; M=SERVED_MODEL
TAG=sys.argv[1] if len(sys.argv)>1 else "run"
s2t=opencc.OpenCC("s2t")
Q={
"de":["Warum ist der Himmel blau? Bitte in etwa 120 Wörtern.","Empfiehl mir einen Wochenendausflug in Deutschland, etwa 120 Wörter.","Wie mache ich zu Hause guten Kaffee? Etwa 120 Wörter.","Erkläre einem Kind, warum es regnet, in etwa 120 Wörtern.","Schreibe einen kurzen Dankesbrief an eine Kollegin.","Gib mir Tipps für besseren Schlaf, etwa 120 Wörter.","Beschreibe den Herbst in einer Stadt in etwa 120 Wörtern.","Wie kann ich beim Lebensmitteleinkauf Geld sparen? Etwa 120 Wörter.","Was ist Inflation? Einfach erklärt, etwa 120 Wörter.","Schreibe eine kurze Geschichte über eine Katze, etwa 150 Wörter."],
"es":["¿Por qué el cielo es azul? Unas 120 palabras.","Recomiéndame una escapada de fin de semana en España, unas 120 palabras.","¿Cómo preparo un buen café en casa? Unas 120 palabras.","Explícale a un niño por qué llueve, en unas 120 palabras.","Escribe una breve carta de agradecimiento a una compañera de trabajo.","Dame consejos para dormir mejor, unas 120 palabras.","Describe el otoño en una ciudad en unas 120 palabras.","¿Cómo puedo ahorrar dinero en la compra del supermercado? Unas 120 palabras.","¿Qué es la inflación? Explicado de forma sencilla, unas 120 palabras.","Escribe un cuento corto sobre un gato, unas 150 palabras."],
"ja":["空はなぜ青いのですか？200字くらいで教えてください。","日本国内の週末旅行のおすすめを200字くらいで教えてください。","家でおいしいコーヒーを淹れるコツを200字くらいで教えてください。","子どもに雨が降る理由を200字くらいで説明してください。","同僚へのお礼の手紙を短く書いてください。","よく眠るためのコツを200字くらいで教えてください。","街の秋の様子を200字くらいで描写してください。","食料品の買い物で節約する方法を200字くらいで教えてください。","インフレとは何か、簡単に200字くらいで説明してください。","猫についての短い物語を300字くらいで書いてください。"],
"zh":["天空為什麼是藍色的？請用大約200字說明。","推薦一個台灣的週末小旅行，大約200字。","在家怎麼泡出好喝的咖啡？大約200字。","跟小朋友解釋為什麼會下雨，大約200字。","寫一封簡短的感謝信給同事。","給我一些睡得更好的建議，大約200字。","描寫城市裡的秋天，大約200字。","買菜時怎麼省錢？大約200字。","什麼是通貨膨脹？簡單說明，大約200字。","寫一個關於貓的短篇故事，大約300字。"],
"th":["ทำไมท้องฟ้าถึงเป็นสีฟ้า อธิบายประมาณ 120 คำ","แนะนำที่เที่ยวสุดสัปดาห์ในประเทศไทย ประมาณ 120 คำ","ชงกาแฟให้อร่อยที่บ้านทำอย่างไร ประมาณ 120 คำ","อธิบายให้เด็กฟังว่าทำไมฝนถึงตก ประมาณ 120 คำ","เขียนจดหมายขอบคุณเพื่อนร่วมงานสั้นๆ","ขอเคล็ดลับการนอนหลับให้ดีขึ้น ประมาณ 120 คำ","บรรยายฤดูฝนในเมือง ประมาณ 120 คำ","จะประหยัดเงินตอนซื้อของกินได้อย่างไร ประมาณ 120 คำ","เงินเฟ้อคืออะไร อธิบายง่ายๆ ประมาณ 120 คำ","เขียนเรื่องสั้นเกี่ยวกับแมว ประมาณ 150 คำ"],
"ko":["하늘은 왜 파란가요? 200자 정도로 설명해 주세요.","한국에서 주말 여행지를 200자 정도로 추천해 주세요.","집에서 맛있는 커피를 내리는 방법을 200자 정도로 알려 주세요.","아이에게 비가 오는 이유를 200자 정도로 설명해 주세요.","동료에게 짧은 감사 편지를 써 주세요.","잠을 잘 자는 방법을 200자 정도로 알려 주세요.","도시의 가을 풍경을 200자 정도로 묘사해 주세요.","장 볼 때 돈을 아끼는 방법을 200자 정도로 알려 주세요.","인플레이션이 무엇인지 쉽게 200자 정도로 설명해 주세요.","고양이에 관한 짧은 이야기를 300자 정도로 써 주세요."],
"ru":["Почему небо голубое? Примерно 120 слов.","Посоветуй, куда поехать на выходные в России, примерно 120 слов.","Как сварить вкусный кофе дома? Примерно 120 слов.","Объясни ребёнку, почему идёт дождь, примерно 120 слов.","Напиши короткое благодарственное письмо коллеге.","Дай советы, как лучше спать, примерно 120 слов.","Опиши осень в городе, примерно 120 слов.","Как сэкономить деньги на покупке продуктов? Примерно 120 слов.","Что такое инфляция? Просто, примерно 120 слов.","Напиши короткий рассказ о кошке, примерно 150 слов."],
}
HAN=r"[一-鿿]"; KANA=r"[぀-ヿ]"; HANG=r"[가-힯]"; CYR=r"[Ѐ-ӿ]"; THAI=r"[฀-๿]"
def big5_l1(c):
    try: b=c.encode("cp950")
    except UnicodeEncodeError: return False
    return 0xA440<=(b[0]<<8|b[1])<=0xC67E
def jis(c):
    try: c.encode("cp932"); return True
    except UnicodeEncodeError: return False
def simp_zh(c): return s2t.convert(c)!=c and not big5_l1(c)
def simp_ja(c): return s2t.convert(c)!=c and not jis(c)
EN_WORD=re.compile(r"(?<![A-Za-z])[a-z]{3,}(?![A-Za-z])")
def strip_code(t): return re.sub(r"`[^`]*`","",t)
def leaks(lang,t):
    t=strip_code(t); out=[]
    if lang in("de","es"): out+=re.findall(HAN+"|"+KANA+"|"+HANG+"|"+CYR+"|"+THAI,t)
    if lang=="ru": out+=re.findall(HAN+"|"+KANA+"|"+HANG+"|"+THAI,t)+EN_WORD.findall(t)
    if lang=="th": out+=re.findall(HAN+"|"+KANA+"|"+HANG+"|"+CYR,t)+EN_WORD.findall(t)
    if lang=="ko": out+=re.findall(HAN+"|"+KANA+"|"+CYR+"|"+THAI,t)+EN_WORD.findall(t)
    if lang=="ja": out+=[c for c in re.findall(HAN,t) if simp_ja(c)]+re.findall(HANG+"|"+CYR+"|"+THAI,t)+EN_WORD.findall(t)
    if lang=="zh": out+=[c for c in re.findall(HAN,t) if simp_zh(c)]+re.findall(KANA+"|"+HANG+"|"+CYR+"|"+THAI,t)+EN_WORD.findall(t)
    return out
NATIVE={"de":r"[a-zäöüß]","es":r"[a-záéíóúñ]","ru":CYR,"th":THAI,"ko":HANG,"ja":KANA+"|"+HAN,"zh":HAN}
async def one(s,lang,q,i,sem,k=0):
    async with sem:
        body={"model":M,"messages":[{"role":"user","content":q}],"max_tokens":900,"temperature":0.7,"top_p":0.8,"top_k":20,
              "chat_template_kwargs":{"enable_thinking":False},"logprobs":True,"top_logprobs":5,"seed":1000+i+100*k}
        async with s.post(URL,json=body) as r: d=await r.json()
    c=d["choices"][0]; text=c["message"]["content"] or ""
    # 逐 token：找出有問題的 token，看前 5 名裡有沒有母語候選
    ranks=[]
    for tk in (c.get("logprobs") or {}).get("content") or []:
        if leaks(lang,tk["token"]) and not re.search(r"`",tk["token"]):
            alts=[a["token"] for a in tk.get("top_logprobs",[])]
            r=next((k for k,a in enumerate(alts) if a!=tk["token"] and re.search(NATIVE[lang],a.lower()) and not leaks(lang,a)),None)
            ranks.append(r)
    return lang,text,leaks(lang,text),ranks
async def main():
    sem=asyncio.Semaphore(20); t0=time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        res=await asyncio.gather(*[one(s,l,q,i,sem) for l in Q for i,q in enumerate(Q[l]) for k in (0,1,2)]) if False else await asyncio.gather(*[one(s,l,q,i,sem,k) for l in Q for i,q in enumerate(Q[l]) for k in (0,1,2)])
    print(f"[{TAG}] {len(res)} 個回答，{time.time()-t0:.0f}s")
    agg=collections.defaultdict(lambda:[0,0,collections.Counter(),0]); allranks=[]
    for lang,text,lk,rk in res:
        a=agg[lang]; a[0]+=1; a[1]+=bool(lk); a[2].update(lk); a[3]+=len(text); allranks+=rk
    tot=sum(a[1] for a in agg.values())
    for l in Q:
        a=agg[l]; print(f"  {l}: {a[1]:2d}/{a[0]} 有夾雜  平均長度 {a[3]//a[0]:4d}  例: {' '.join(w for w,_ in a[2].most_common(8))}")
    print(f"  合計 {tot}/{len(res)}")
    rc=collections.Counter("前5名沒有" if r is None else f"母語候選在第{r+1}名" for r in allranks)
    print("  夾雜 token 的母語替代：", dict(rc))
    json.dump([{"lang":l,"text":t,"leaks":k} for l,t,k,_ in res],open(f"leak_{TAG}.json","w"),ensure_ascii=False)
if __name__=="__main__": asyncio.run(main())
