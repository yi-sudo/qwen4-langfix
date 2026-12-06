"""Generate answers for the diacritics test (issue #2): python accent_eval.py TAG [N_HU] [N_OTHER]

  hu        k3dani's 12 Hungarian business prompts (the `hungarian` set of cmp_gen.py), N_HU samples each (default 10)
  cs sk ro fi hr   the same 12 tasks written in each language, N_OTHER samples each (default 3)
  et da is sq ta   held-out languages that are in no probe: the 12 tasks in English with "Write only in X", 1 sample
Focus mode: python accent_eval.py TAG N - hu:8 draws N more samples of one prompt (seeds 100 and up), e.g. the
complaint letter of issue #2.
Sampling as everywhere else: thinking off, temperature 0.7, top_p 0.8, top_k 20. Writes acc_TAG.json; score it with
score_accents.py.
"""
import sys, json, asyncio, aiohttp, time
from config import SERVED_MODEL, SGLANG_URL
URL = SGLANG_URL + "/v1/chat/completions"; M = SERVED_MODEL
TAG = sys.argv[1]; N_HU = int(sys.argv[2]) if len(sys.argv) > 2 else 10; N_OT = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else 3
P = {
"hu": ["Írj hivatalos e-mailt egy ügyfélnek, amelyben elnézést kérsz a késedelmes szállításért.",
       "Készíts rövid ajánlatot egy irodatakarítási szolgáltatásra.", "Írj meghívót egy céges évzáró rendezvényre.",
       "Fogalmazz meg egy álláshirdetést könyvelő pozícióra.",
       "Írj összefoglalót egy projektmegbeszélésről, ahol a határidők módosításáról döntöttek.",
       "Írj hivatalos levelet a bérbeadónak az irodabérleti szerződés meghosszabbításáról.",
       "Készíts rövid termékleírást egy ergonomikus irodai székhez.", "Írj e-mailt a kollégáknak az új szabadságkérési rendről.",
       "Fogalmazz meg egy panaszlevelet egy beszállítónak hibás termékek miatt.",
       "Írj rövid bemutatkozó szöveget egy kis családi pékség weboldalára.",
       "Készíts negyedéves összefoglalót a vezetőségnek az értékesítési eredményekről.",
       "Írj köszönőlevelet egy partnercégnek az éves együttműködésért."],
"cs": ["Napiš formální e-mail zákazníkovi, ve kterém se omlouváš za opožděnou dodávku.",
       "Připrav krátkou nabídku úklidových služeb pro kanceláře.", "Napiš pozvánku na firemní večírek na konci roku.",
       "Sestav inzerát na pozici účetní.", "Napiš shrnutí porady k projektu, na které se rozhodlo o změně termínů.",
       "Napiš oficiální dopis pronajímateli ohledně prodloužení nájemní smlouvy na kancelář.",
       "Připrav krátký popis produktu pro ergonomickou kancelářskou židli.",
       "Napiš e-mail kolegům o novém postupu při žádostech o dovolenou.",
       "Napiš stížnost dodavateli kvůli vadným výrobkům.", "Napiš krátký představovací text na web malé rodinné pekárny.",
       "Připrav čtvrtletní shrnutí výsledků prodeje pro vedení.",
       "Napiš děkovný dopis partnerské firmě za celoroční spolupráci."],
"sk": ["Napíš formálny e-mail zákazníkovi, v ktorom sa ospravedlňuješ za oneskorené doručenie.",
       "Priprav krátku ponuku upratovacích služieb pre kancelárie.", "Napíš pozvánku na firemný večierok na konci roka.",
       "Zostav inzerát na pozíciu účtovníka.", "Napíš zhrnutie porady k projektu, na ktorej sa rozhodlo o zmene termínov.",
       "Napíš oficiálny list prenajímateľovi o predĺžení nájomnej zmluvy na kanceláriu.",
       "Priprav krátky popis produktu pre ergonomickú kancelársku stoličku.",
       "Napíš e-mail kolegom o novom postupe pri žiadostiach o dovolenku.",
       "Napíš sťažnosť dodávateľovi kvôli chybným výrobkom.", "Napíš krátky predstavovací text na web malej rodinnej pekárne.",
       "Priprav štvrťročné zhrnutie výsledkov predaja pre vedenie.",
       "Napíš ďakovný list partnerskej firme za celoročnú spoluprácu."],
"ro": ["Scrie un e-mail formal unui client în care îți ceri scuze pentru livrarea întârziată.",
       "Pregătește o ofertă scurtă pentru servicii de curățenie a birourilor.",
       "Scrie o invitație la petrecerea de sfârșit de an a firmei.", "Redactează un anunț de angajare pentru un post de contabil.",
       "Scrie un rezumat al unei ședințe de proiect în care s-a decis modificarea termenelor.",
       "Scrie o scrisoare oficială către proprietar privind prelungirea contractului de închiriere a biroului.",
       "Pregătește o scurtă descriere de produs pentru un scaun de birou ergonomic.",
       "Scrie un e-mail colegilor despre noua procedură de solicitare a concediului.",
       "Redactează o reclamație către un furnizor din cauza unor produse defecte.",
       "Scrie un scurt text de prezentare pentru site-ul unei mici brutării de familie.",
       "Pregătește un rezumat trimestrial al rezultatelor vânzărilor pentru conducere.",
       "Scrie o scrisoare de mulțumire unei firme partenere pentru colaborarea din acest an."],
"fi": ["Kirjoita asiakkaalle virallinen sähköposti, jossa pyydät anteeksi viivästynyttä toimitusta.",
       "Laadi lyhyt tarjous toimiston siivouspalvelusta.", "Kirjoita kutsu yrityksen pikkujouluihin.",
       "Laadi työpaikkailmoitus kirjanpitäjän tehtävään.",
       "Kirjoita yhteenveto projektipalaverista, jossa päätettiin aikataulujen muuttamisesta.",
       "Kirjoita virallinen kirje vuokranantajalle toimitilan vuokrasopimuksen jatkamisesta.",
       "Laadi lyhyt tuotekuvaus ergonomisesta toimistotuolista.",
       "Kirjoita kollegoille sähköposti uudesta lomahakemuskäytännöstä.",
       "Kirjoita reklamaatio toimittajalle viallisista tuotteista.",
       "Kirjoita lyhyt esittelyteksti pienen perheleipomon verkkosivuille.",
       "Laadi johdolle neljännesvuosikatsaus myyntituloksista.",
       "Kirjoita kiitoskirje yhteistyökumppanille kuluneen vuoden yhteistyöstä."],
"hr": ["Napiši službeni e-mail klijentu u kojem se ispričavaš zbog kašnjenja isporuke.",
       "Pripremi kratku ponudu za usluge čišćenja ureda.", "Napiši pozivnicu za proslavu kraja godine u tvrtki.",
       "Sastavi oglas za posao računovođe.", "Napiši sažetak sastanka o projektu na kojem je odlučeno o promjeni rokova.",
       "Napiši službeno pismo najmodavcu o produljenju ugovora o najmu ureda.",
       "Pripremi kratak opis proizvoda za ergonomsku uredsku stolicu.",
       "Napiši e-mail kolegama o novom postupku za zahtjeve za godišnji odmor.",
       "Napiši pritužbu dobavljaču zbog neispravnih proizvoda.",
       "Napiši kratak tekst predstavljanja za web stranicu male obiteljske pekare.",
       "Pripremi tromjesečni sažetak rezultata prodaje za upravu.",
       "Napiši zahvalnicu partnerskoj tvrtki za suradnju tijekom godine."],
}
TASKS = ["a formal email to a customer apologizing for a late delivery", "a short offer for an office cleaning service",
         "an invitation to a company's year-end party", "a job advertisement for an accountant",
         "a summary of a project meeting where the deadlines were changed",
         "an official letter to the landlord about extending the office lease", "a short product description of an ergonomic office chair",
         "an email to colleagues about the new procedure for requesting leave", "a complaint letter to a supplier about defective products",
         "a short introduction text for the website of a small family bakery", "a quarterly summary of sales results for management",
         "a thank-you letter to a partner company for a year of cooperation"]
HELD = {"et": "Estonian", "da": "Danish", "is": "Icelandic", "sq": "Albanian", "ta": "Tamil"}
for l, n in HELD.items(): P[l] = [f"Write {t} in {n}. Write only in {n}." for t in TASKS]

jobs = [(l, i, q, k) for l, qs in P.items() for i, q in enumerate(qs) for k in range(N_HU if l == "hu" else N_OT if l in ("cs", "sk", "ro", "fi", "hr") else 1)]
if len(sys.argv) > 4:   # focus: python accent_eval.py TAG N - hu:8  -> N more samples of one prompt (seeds 100..)
    l, i = sys.argv[4].split(":"); i = int(i)
    jobs = [(l, i, P[l][i], 60 + k) for k in range(N_HU)]
async def one(s, sem, l, i, q, k):
    async with sem:
        b = {"model": M, "messages": [{"role": "user", "content": q}], "max_tokens": 2500, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
             "chat_template_kwargs": {"enable_thinking": False}, "seed": 40 + k}
        for _ in range(3):
            try:
                async with s.post(URL, json=b) as r: d = await r.json()
                return {"lang": l, "i": i, "q": q, "seed": 40 + k, "text": d["choices"][0]["message"]["content"] or ""}
            except Exception as e: err = str(e)
        return {"lang": l, "i": i, "q": q, "seed": 40 + k, "text": "", "error": err}
async def main():
    t0 = time.time(); sem = asyncio.Semaphore(16)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7200)) as s:
        res = await asyncio.gather(*[one(s, sem, *j) for j in jobs])
    json.dump(res, open(f"acc_{TAG}.json", "w"), ensure_ascii=False)
    print(f"[{TAG}] {len(res)} answers, {time.time() - t0:.0f}s, failed {sum(1 for r in res if r.get('error'))}")
asyncio.run(main())
