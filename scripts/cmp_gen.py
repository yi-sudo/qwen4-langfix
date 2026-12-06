import os
"""社群評測對照：照各家公開的條件產生回答，存成 cmp_<TAG>.json。用法：python cmp_gen.py TAG"""
import asyncio, aiohttp, json, sys, time
from config import SGLANG_URL, SERVED_MODEL
URL = SGLANG_URL + "/v1/chat/completions"; M = SERVED_MODEL; TAG = sys.argv[1]
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
NT = dict(temperature=0.7, top_p=0.8, top_k=20)                     # 官方非思考取樣
NTP = dict(NT, presence_penalty=1.5)                                 # 加上官方 presence_penalty

JA = ["東京の四季について説明する文章を書いてください。", "お世話になった先輩へのお礼のメールを書いてください。",
      "家庭でできるカレーの作り方を教えてください。", "雨はどのようにしてできるのか、わかりやすく説明してください。",
      "朝の散歩の良さについて短いエッセイを書いてください。", "初めて京都を訪れる人へのアドバイスを書いてください。"]
ZH = ["请写一段介绍北京四季的文字。", "写一封感谢老师的邮件。", "教我在家做红烧肉。",
      "用通俗的语言解释彩虹是怎么形成的。", "写一篇关于读书好处的短文。", "给第一次去上海的游客一些建议。"]
EL = ["Πώς καθαρίζω το ψυγείο από τις μυρωδιές;", "Πόσο κάνει 17 επί 6;", "Ποια είναι η πρωτεύουσα της Πορτογαλίας;",
      "Τι να μαγειρέψω απόψε με κοτόπουλο και πατάτες;", "Γιατί ο ουρανός είναι μπλε;", "Πώς βγάζω λεκέ από κρασί στο τραπεζομάντιλο;",
      "Πόσα λεπτά έχει μια μέρα;", "Ποιος έγραψε την Οδύσσεια;", "Τι καιρό κάνει συνήθως στην Κρήτη τον Αύγουστο;",
      "Πώς ποτίζω σωστά τον βασιλικό;", "Πόσο κάνει 144 διά 12;", "Ποιο είναι το ψηλότερο βουνό της Ελλάδας;",
      "Πώς να κοιμηθώ καλύτερα το βράδυ;", "Τι σημαίνει η λέξη «φιλότιμο»;", "Καλημέρα! Τι κάνεις σήμερα;",
      "Πώς ξεβουλώνω τον νεροχύτη χωρίς χημικά;", "Πόσες μέρες έχει ένα δίσεκτο έτος;", "Ποιος ήταν ο Μέγας Αλέξανδρος;",
      "Πώς φτιάχνω τζατζίκι;", "Πόσο είναι το 15% του 200;", "Ποια θάλασσα βρέχει την Ελλάδα στα δυτικά;",
      "Πώς φροντίζω μια γάτα που μόλις υιοθέτησα;", "Γιατί πέφτουν τα φύλλα το φθινόπωρο;", "Πώς μπορώ να εξοικονομήσω ρεύμα στο σπίτι;",
      "Πόσο κάνει 9 στο τετράγωνο;", "Ποιος ανακάλυψε την πενικιλίνη;", "Τι να κάνω ένα βροχερό Σαββατοκύριακο;",
      "Πώς καθαρίζω τα τζάμια χωρίς σημάδια;", "Πόσα χιλιόμετρα είναι ένα μίλι περίπου;", "Ποια είναι η μεγαλύτερη χώρα του κόσμου σε έκταση;",
      "Πώς βράζω τέλεια αυγά μελάτα;", "Τι είναι η φωτοσύνθεση;", "Πόσο κάνει 250 συν 375;",
      "Πώς να ξεκινήσω τρέξιμο ως αρχάριος;", "Ποιος ζωγράφισε τη Μόνα Λίζα;", "Πώς απομακρύνω τα μυρμήγκια από την κουζίνα;",
      "Τι γλώσσα μιλούν στη Βραζιλία;", "Πώς φτιάχνω ελληνικό καφέ;", "Πόσες ώρες είναι τρεις μέρες;",
      "Γιατί η θάλασσα είναι αλμυρή;", "Πώς οργανώνω καλύτερα την ντουλάπα μου;", "Ποιο είναι το εθνικό πιάτο της Ιταλίας;",
      "Πώς να μάθω μια νέα γλώσσα πιο γρήγορα;", "Πόσο κάνει 7 επί 8 μείον 10;", "Τι γιορτάζουμε στις 25 Μαρτίου;",
      "Πώς διατηρώ φρέσκο το ψωμί περισσότερες μέρες;", "Ποιο είναι το μεγαλύτερο νησί της Ελλάδας;", "Πώς χαλαρώνω μετά από μια κουραστική μέρα;",
      "Τι είναι ένα ηφαίστειο;", "Ποια φυτά αντέχουν σε μπαλκόνι με πολύ ήλιο;"]
EL_SYS = "Απάντησε στα ελληνικά με μία ή δύο προτάσεις."
RU = ["Напиши подробную статью (около 400 слов) о том, как правильно организовать рабочее место дома.",
      "Подробно расскажи об истории Санкт-Петербурга от основания до наших дней.",
      "Напиши рассказ о старом рыбаке, который нашёл в сети странную бутылку с письмом.",
      "Объясни подробно и простым языком, как работает иммунная система человека.",
      "Составь подробный план путешествия по Золотому кольцу России на неделю.",
      "Напиши эссе о плюсах и минусах удалённой работы.",
      "Подробно опиши, как ухаживать за комнатными растениями зимой.",
      "Напиши письмо другу, в котором ты рассказываешь о своём переезде в другой город."]
TW = ["用繁體中文解釋什麼是 perplexity", "用繁體中文說明 Transformer 模型的基本原理", "什麼是 API 金鑰？要怎麼安全保存？",
      "請解釋什麼是機器學習中的過擬合", "用繁體中文介紹台灣的健保制度", "如何在 Python 讀取 CSV 檔案？請用繁體中文說明",
      "請說明什麼是雲端運算", "用繁體中文解釋區塊鏈是什麼", "請介紹如何準備求職面試", "用繁體中文解釋什麼是通貨膨脹"]
HU = ["Írj hivatalos e-mailt egy ügyfélnek, amelyben elnézést kérsz a késedelmes szállításért.",
      "Készíts rövid ajánlatot egy irodatakarítási szolgáltatásra.", "Írj meghívót egy céges évzáró rendezvényre.",
      "Fogalmazz meg egy álláshirdetést könyvelő pozícióra.",
      "Írj összefoglalót egy projektmegbeszélésről, ahol a határidők módosításáról döntöttek.",
      "Írj hivatalos levelet a bérbeadónak az irodabérleti szerződés meghosszabbításáról.",
      "Készíts rövid termékleírást egy ergonomikus irodai székhez.", "Írj e-mailt a kollégáknak az új szabadságkérési rendről.",
      "Fogalmazz meg egy panaszlevelet egy beszállítónak hibás termékek miatt.",
      "Írj rövid bemutatkozó szöveget egy kis családi pékség weboldalára.",
      "Készíts negyedéves összefoglalót a vezetőségnek az értékesítési eredményekről.",
      "Írj köszönőlevelet egy partnercégnek az éves együttműködésért."]
DE = [f"Schreibe einen ausgewogenen Text (ca. 400 Wörter) mit Pro- und Contra-Argumenten {t}."
      for t in ["zum Tempolimit auf deutschen Autobahnen", "zur Vier-Tage-Woche",
                "zum Verbot neuer Verbrennungsmotoren ab 2035", "zur Wiedereinführung der Wehrpflicht"]]
TH = ["ช่วยอธิบายว่าทำไมท้องฟ้าถึงเป็นสีฟ้า", "แนะนำสถานที่ท่องเที่ยวในเชียงใหม่", "เขียนอีเมลขอบคุณหัวหน้าที่ช่วยเหลือในโครงการ",
      "วิธีทำต้มยำกุ้งแบบง่าย ๆ", "อธิบายประวัติศาสตร์ของกรุงศรีอยุธยาโดยสังเขป", "เขียนเรื่องสั้นเกี่ยวกับแมวที่หลงทาง",
      "วิธีดูแลสุขภาพในช่วงหน้าฝน", "อธิบายว่าเงินเฟ้อคืออะไร"]
TWN = ["幫我介紹一下台南有什麼好吃的", "怎麼準備公務員考試比較有效率？", "寫一封給房東的信，說明熱水器壞了",
       "颱風天要做哪些準備？", "介紹一下日月潭的歷史", "推薦幾本適合高中生的書", "健保卡遺失要怎麼補辦？", "幫我寫一段朋友婚禮的祝福詞"]
KO = ["서울에서 가볼 만한 곳을 추천해 주세요.", "김치찌개 만드는 방법을 알려 주세요.", "하늘이 왜 파란지 설명해 주세요.",
      "상사에게 보낼 감사 이메일을 써 주세요.", "조선 시대의 역사를 간단히 설명해 주세요.", "건강한 수면 습관에 대해 알려 주세요.",
      "인플레이션이 무엇인지 쉽게 설명해 주세요.", "고양이를 처음 키우는 사람에게 조언해 주세요.", "봄에 관한 짧은 시를 써 주세요.",
      "면접 준비 방법을 알려 주세요.", "한국의 설날 풍습을 소개해 주세요.", "재택근무의 장단점을 설명해 주세요.",
      "제주도 여행 일정을 짜 주세요.", "스트레스를 줄이는 방법을 알려 주세요.", "친구에게 생일 축하 편지를 써 주세요."]

jobs = []  # (測試名, 題目, 訊息, 參數)
def add(test, q, msgs, params, n=1, seed0=0):
    for k in range(n):
        jobs.append((test, q, msgs, dict(params, seed=seed0 + k)))
for q in JA + ZH:                                            # HF #45：greedy ×1 + 0.7/0.8 ×4，非思考
    add("hf45_greedy", q, [{"role": "user", "content": q}], dict(OFF, temperature=0, max_tokens=2000))
    add("hf45_t07", q, [{"role": "user", "content": q}], dict(OFF, temperature=0.7, top_p=0.8, max_tokens=2000), n=4, seed0=10)
for q in EL:                                                 # 希臘文：50 短題、希臘文 system prompt、temp 0.3、160 token
    add("greek", q, [{"role": "system", "content": EL_SYS}, {"role": "user", "content": q}], dict(OFF, temperature=0.3, max_tokens=160))
for q in RU:                                                 # 俄文：長文 ×6，0.7/0.8
    add("russian", q, [{"role": "user", "content": q}], dict(OFF, temperature=0.7, top_p=0.8, max_tokens=3000), n=6, seed0=20)
for q in TW:                                                 # CyberQ：溫度 0 ×1，官方非思考取樣 ×3
    add("cyberq_t0", q, [{"role": "user", "content": q}], dict(OFF, temperature=0, max_tokens=2500))
    add("cyberq_rec", q, [{"role": "user", "content": q}], dict(OFF, **NTP, max_tokens=2500), n=3, seed0=30)
for q in HU:                                                 # 匈牙利文：商務寫作 ×2
    add("hungarian", q, [{"role": "user", "content": q}], dict(OFF, **NT, max_tokens=2500), n=2, seed0=40)
for q in DE:                                                 # 德文：正反論述 ×3，思考 xhigh，溫度 1.0
    add("german", q, [{"role": "user", "content": q}], dict(temperature=1.0, top_p=0.95, top_k=20, reasoning_effort="xhigh",
                                                            max_tokens=16000), n=3, seed0=50)
for name, qs, n in [("lora_thai", TH, 2), ("lora_tw", TWN, 2), ("lora_ko", KO, 3)]:   # LoRA 卡的三組，非思考
    for q in qs:
        add(name, q, [{"role": "user", "content": q}], dict(OFF, **NT, max_tokens=2500), n=n, seed0=60)

if os.environ.get("CMP_ONLY"):                               # e.g. CMP_ONLY=german: only these tests
    jobs = [j for j in jobs if j[0] in os.environ["CMP_ONLY"].split(",")]

async def one(s, sem, job):
    test, q, msgs, p = job
    async with sem:
        for _ in range(3):
            try:
                async with s.post(URL, json=dict({"model": M, "messages": msgs}, **p)) as r:
                    d = await r.json()
                return {"test": test, "q": q, "text": d["choices"][0]["message"]["content"] or ""}
            except Exception as e:
                err = str(e)
        return {"test": test, "q": q, "text": "", "error": err}

async def main():
    t0 = time.time(); sem = asyncio.Semaphore(32)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7200)) as s:
        res = await asyncio.gather(*[one(s, sem, j) for j in jobs])
    json.dump(res, open(f"cmp_{TAG}.json", "w"), ensure_ascii=False)
    print(f"[{TAG}] {len(res)} 個回答，{time.time() - t0:.0f} 秒，失敗 {sum(1 for r in res if r.get('error'))}")
asyncio.run(main())
