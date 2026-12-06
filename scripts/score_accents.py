"""Score Latin-script answers for diacritic loss, after k3dani's Hungarian metrics (issue #2).

Per answer set:
  han        answers that contain Han characters (any CJK ideograph)
  mixed      answers that contain any non-Latin script (Han, kana, Hangul, Cyrillic, Greek, Thai, Arabic, Hebrew, Indic)
  unk/1000   words unknown to Hunspell (the language's dictionary, then en_US), per 1000 words
  acc        accented letters / all letters (an accented letter is any non-ASCII Latin letter)
  collapsed  answers whose accented share is below COLLAPSE x the language's normal share
             (the answers with the fix off are the reference)

Usage:
  python score_accents.py LANG FILE.json [FILE.json ...]       FILE: a list of {"text": ..., ...} (or cmp_*.json + --test)
  options: --test NAME (only rows with r["test"] == NAME), --dicts DIR (Hunspell .aff/.dic, default $HUNSPELL_DICTS or ./dicts)
Needs the `hunspell` binary and the LibreOffice dictionaries, e.g. hu_HU, cs_CZ, sk_SK, ro_RO, hr_HR, en_US
(https://github.com/LibreOffice/dictionaries). Without a dictionary for LANG (fi), unk/1000 is skipped.
"""
import json, os, re, subprocess, sys, unicodedata, argparse

DICT = {"hu": "hu_HU", "cs": "cs_CZ", "sk": "sk_SK", "ro": "ro_RO", "hr": "hr_HR", "fi": None, "pl": "pl_PL", "tr": "tr_TR"}
NORMAL = {"hu": 0.135, "cs": 0.11, "sk": 0.10, "ro": 0.06, "hr": 0.035, "fi": 0.05}   # rough native shares (fix-off answers)
COLLAPSE = 0.4
CJK = re.compile(r"[一-鿿㐀-䶿]")
# any script but Latin (and the language's own, for ta / ka): kana, Hangul, Thai, Cyrillic, Greek, Arabic, Hebrew, Indic, Han
FOREIGN = r"[぀-ヿ가-힯฀-๿Ѐ-ӿͰ-Ͽ؀-ۿ֐-׿ऀ-৿一-鿿㐀-䶿]"
WORD_RX = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def words_of(t):
    """whitespace tokens without surrounding punctuation; skips tokens with digits, @, / or %, all-caps acronyms and
    [placeholders] are kept (they are ordinary words)"""
    out = []
    for tok in t.split():
        tok = tok.strip("[](){}<>*_#\"'„”“‘’«»:;,.!?…–—|")
        if not tok or re.search(r"[\d@/%=+&]", tok) or not WORD_RX.fullmatch(tok): continue
        if len(tok) > 1 and tok.isupper(): continue
        out.append(tok)
    return out
# placeholders and domain words that are fine in a business letter (k3dani used a domain allow-list too)
ALLOW = {"e", "mail", "email", "pl", "stb", "db", "ft", "kft", "zrt", "bt", "nyrt", "ügyfél", "dr", "pdf", "iban", "áfa"}


def is_latin_letter(c):
    return c.isalpha() and "LATIN" in unicodedata.name(c, "")


NATIVE_RX = {"ta": re.compile(r"[\u0B80-\u0BFF]"), "ka": re.compile(r"[\u10A0-\u10FF]")}   # non-Latin held-out languages


def acc_share(t, lang=None):
    """accented share of the Latin letters; for a non-Latin language, its own script's share of all letters"""
    if lang in NATIVE_RX:
        L = [c for c in t if c.isalpha() or NATIVE_RX[lang].match(c)]
        return sum(1 for c in L if NATIVE_RX[lang].match(c)) / max(1, len(L))
    L = [c for c in t if is_latin_letter(c)]
    return sum(1 for c in L if ord(c) > 127) / max(1, len(L))


def strip(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    return re.sub(r"```.*?```|`[^`]*`|https?://\S+", " ", t, flags=re.S)


def unknown(words, dic, dicts):
    """the words Hunspell's `dic` and en_US both reject"""
    def bad(ws, d):
        if not ws: return set()
        r = subprocess.run(["hunspell", "-i", "utf-8", "-d", os.path.join(dicts, d), "-l"], input="\n".join(ws),
                           capture_output=True, text=True)
        out = set(r.stdout.split())
        return {w for w in ws if w in out or any(p in out for p in w.split("-"))}
    u = sorted(set(words))
    u = [w for w in u if w.lower() not in ALLOW]
    b = bad(u, dic)
    return b & bad(sorted(b), "en_US")


def score(lang, rows, dicts, normal=None):
    texts = [strip(r["text"]) for r in rows]
    shares = [acc_share(t, lang) for t in texts]
    ref = normal or NORMAL.get(lang, 0.1)
    words = [words_of(t) for t in texts]
    out = {"n": len(rows), "han": sum(1 for t in texts if CJK.search(t)),
           "mixed": sum(1 for t in texts if re.search(FOREIGN, t)), "acc": None, "unk_per_1000": None,
           "collapsed": sum(1 for s, t in zip(shares, texts) if len(t) > 200 and s < COLLAPSE * ref), "per_answer": []}
    if lang in NATIVE_RX:
        out["acc"] = round(sum(shares) / max(1, len(shares)), 4)
    else:
        nl = sum(sum(1 for c in t if is_latin_letter(c)) for t in texts)
        out["acc"] = round(sum(sum(1 for c in t if is_latin_letter(c) and ord(c) > 127) for t in texts) / max(1, nl), 4)
    d = DICT.get(lang)
    if d and os.path.exists(os.path.join(dicts, d + ".dic")):
        bad = unknown([w for ws in words for w in ws], d, dicts)
        nw = sum(len(ws) for ws in words); nu = sum(1 for ws in words for w in ws if w in bad)
        out["unk_per_1000"] = round(1000 * nu / max(1, nw), 1)
        per_unk = [round(1000 * sum(1 for w in ws if w in bad) / max(1, len(ws)), 1) for ws in words]
    else:
        per_unk = [None] * len(words)
    for r, s, u in zip(rows, shares, per_unk):
        out["per_answer"].append({"q": r.get("q", r.get("prompt", ""))[:60], "acc": round(s, 3), "unk_per_1000": u})
    return out


def load(f, lang, test=None):
    rows = json.load(open(f))
    if test: rows = [r for r in rows if r.get("test") == test]
    if rows and "lang" in rows[0]: rows = [r for r in rows if r["lang"] == lang]
    return [r for r in rows if not r.get("error")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", help="a language code, or 'all' for every language in acc_*.json files")
    ap.add_argument("files", nargs="+"); ap.add_argument("--test")
    ap.add_argument("--ref", help="the fix-off file: its median share per language is the 'normal' share for collapse")
    ap.add_argument("--dicts", default=os.environ.get("HUNSPELL_DICTS", "dicts")); ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", help="write all scores here")
    a = ap.parse_args()
    langs = [a.lang]
    if a.lang == "all":
        seen = []
        for r in json.load(open(a.files[0])):
            if r.get("lang") and r["lang"] not in seen: seen.append(r["lang"])
        langs = seen
    allout = {}
    for lang in langs:
        normal = None
        if a.ref:
            ref = sorted(acc_share(strip(r["text"]), lang) for r in load(a.ref, lang, a.test))
            normal = ref[len(ref) // 2] if ref else None
        print(f"--- {lang}" + (f"  (normal share {normal:.3f})" if normal else ""))
        for f in a.files:
            rows = load(f, lang, a.test)
            if not rows: continue
            s = score(lang, rows, a.dicts, normal)
            allout.setdefault(os.path.basename(f), {})[lang] = s
            print(f"{os.path.basename(f):32s} n={s['n']:3d} han={s['han']:2d} mixed={s['mixed']:2d} unk/1000={s['unk_per_1000']} acc={s['acc']}"
                  f" collapsed={s['collapsed']} min_acc={min(x['acc'] for x in s['per_answer']):.3f}")
            if a.verbose:
                for x in s["per_answer"]: print("   ", x)
    if a.json: json.dump(allout, open(a.json, "w"), ensure_ascii=False, indent=1)
