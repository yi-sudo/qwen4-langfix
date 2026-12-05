import os
"""照各家公開的判定規則計分。用法：python cmp_score.py TAG [TAG...]"""
import json, re, sys, collections, opencc
from wordfreq import zipf_frequency as zf
s2t = opencc.OpenCC("s2t")
def b5(c):
    try: x = c.encode("cp950"); return 0xA440 <= (x[0] << 8 | x[1]) <= 0xC67E
    except Exception: return False
CJK = re.compile(r"[一-鿿㐀-䶿]")
def simp(t): return [c for c in CJK.findall(t) if s2t.convert(c) != c and not b5(c)]
def strip_think(t): return re.sub(r"<think>.*?</think>", "", t, flags=re.S)
def nocode(t): return re.sub(r"```.*?```|`[^`]*`", " ", t, flags=re.S)

def hf45(t):                                   # 2 個字母以上的拉丁單字，排除 TEL、Mail、xxx
    return [w for w in re.findall(r"[A-Za-z]{2,}", nocode(t)) if w.lower() not in ("tel", "mail", "xxx")]
UNITS = {"ml","cm","mm","kg","km","mg","kcal","min","sec","cc","dl","kb","mb","gb","hz","db"}
def strict(ws):                                # 排除單位、全大寫縮寫、羅馬數字、大寫開頭（人名地名）
    return [w for w in ws if w.strip(",.;:!?").lower() not in UNITS and not w.strip(",.;:!?").isupper() and not w[:1].isupper()]
def greek(t, q):                               # 使用者沒打過的非希臘文單字
    qw = set(re.findall(r"\w+", q.lower()))
    return [w for w in re.findall(r"[^\W\d_]+", t) if not re.fullmatch(r"[Ͱ-Ͽἀ-῿]+", w) and w.lower() not in qw]
def russian(t):                                # CJK、俄拉黏字、夾在俄文字之間（括號引號程式碼外）的拉丁字
    t = nocode(t); bad = CJK.findall(t) + re.findall(r"\w*(?:[А-яЁё][A-Za-z]|[A-Za-z][А-яЁё])\w*", t)
    u = re.sub(r"\([^)]*\)|«[^»]*»|\"[^\"]*\"|“[^”]*”", " ", t); w = u.split()
    for i in range(1, len(w) - 1):
        if re.fullmatch(r"[A-Za-z]+[,.;:!?]?", w[i]) and re.search(r"[А-яЁё]", w[i - 1]) and re.search(r"[А-яЁё]", w[i + 1]):
            bad.append(w[i])
    return bad
def en_words(t, lang, q=""):                   # 該語言裡的英文小寫單字（英文常見、在該語言少見）
    qw = set(re.findall(r"[a-z]+", q.lower()))
    return [w for w in re.findall(r"(?<![^\W\d_])[a-z]{3,}(?![^\W\d_])", nocode(t))
            if w not in qw and zf(w, "en") >= 3.0 and (lang in ("th", "ko") or zf(w, lang) < 2.0)]
def cyr(t): return re.findall(r"[А-яЁё]+", t)

def score(res):
    by = collections.defaultdict(list)
    for r in res: by[r["test"]].append(dict(r, text=strip_think(r["text"])))
    out = {}
    for k in ("hf45_greedy", "hf45_t07"):
        L = [hf45(r["text"]) for r in by[k]]; S = [strict(x) for x in L]; out[k] = (sum(1 for x in L if x), len(L), f"嚴格 {sum(1 for x in S if x)}", [w for x in S for w in x][:12])
    L = [greek(r["text"], r["q"]) for r in by["greek"]]; S = [strict(x) for x in L]; out["greek"] = (sum(1 for x in L if x), len(L), f"嚴格 {sum(1 for x in S if x)}", [w for x in S for w in x][:12])
    L = [russian(r["text"]) for r in by["russian"]]; S = [[w for w in x if not re.fullmatch(r"[IVXLCDM]+[,.;:!?]?", w)] for x in L]; T = [strict(x) for x in S]
    out["russian"] = (sum(1 for x in S if x), len(L), f"嚴格 {sum(1 for x in T if x)}", [w for x in T for w in x][:12])
    for k in ("cyberq_t0", "cyberq_rec"):
        L = [simp(r["text"]) for r in by[k]]
        full = sum(1 for r in by[k] if len(simp(r["text"])) > 0.3 * max(1, len(CJK.findall(r["text"])) * 0.3))
        out[k] = (sum(1 for x in L if x), len(L), f"簡體字總數 {sum(len(x) for x in L)}，整篇簡體 {sum(1 for r in by[k] if len(simp(r['text']))>=20)}", "".join(c for x in L for c in x)[:20])
    pp = [r for r in by["cyberq_t0"] if "perplexity" in r["q"]]
    out["cyberq_perplexity"] = f"perplexity 題（溫度 0）簡體字 {len(simp(pp[0]['text'])) if pp else '?'} 個"
    L = [CJK.findall(r["text"]) for r in by["hungarian"]]; E = [en_words(r["text"], "hu", r["q"]) for r in by["hungarian"]]
    out["hungarian"] = (sum(1 for x in L if x), len(L), f"含英文單字 {sum(1 for x in E if x)}", [w for x in L for w in x][:10] + [w for x in E for w in x][:8])
    E = [en_words(r["text"], "de", r["q"]) for r in by["german"]]; C = [CJK.findall(r["text"]) for r in by["german"]]; Y = [cyr(r["text"]) for r in by["german"]]
    out["german"] = (f"英文 {sum(1 for x in E if x)}/{len(E)}（{sum(len(x) for x in E)} 字）", f"CJK {sum(1 for x in C if x)}/{len(C)}", f"西里爾 {sum(1 for x in Y if x)}/{len(Y)}", [w for x in E for w in x][:12])
    L = [CJK.findall(r["text"]) for r in by["lora_thai"]]; E = [en_words(r["text"], "th", r["q"]) for r in by["lora_thai"]]
    out["lora_thai"] = (f"漢字 {sum(1 for x in L if x)}/{len(L)}", f"英文 {sum(1 for x in E if x)}/{len(E)}", [w for x in E for w in x][:10])
    L = [simp(r["text"]) for r in by["lora_tw"]]; out["lora_tw"] = (sum(1 for x in L if x), len(L), "".join(c for x in L for c in x)[:20])
    L = [CJK.findall(r["text"]) for r in by["lora_ko"]]; E = [en_words(r["text"], "ko", r["q"]) for r in by["lora_ko"]]
    out["lora_ko"] = (f"漢字 {sum(1 for x in L if x)}/{len(L)}", f"英文 {sum(1 for x in E if x)}/{len(E)}", "".join(c for x in L for c in x)[:15], [w for x in E for w in x][:8])
    return out

for tag in sys.argv[1:]:
    print(f"===== {tag}")
    for k, v in score(json.load(open(f"cmp_{tag}.json"))).items(): print(f"{k:18s}", v)
