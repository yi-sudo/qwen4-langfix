# qwen4-langfix

**A training-free fix for Qwen4-35B-A3B dropping Chinese characters, English words and other scripts into non-English answers.**

[English](README.md) · [日本語](README.ja.md) · [繁體中文](README.zh-TW.md) · [한국어](README.ko.md) · [Deutsch](README.de.md)

## What this solves

Qwen4-35B-A3B often switches language in the middle of a sentence when it answers in something other than English. The inserted word usually means the right thing; it is just in the wrong language:

- Traditional Chinese answers get Simplified characters: 魚池**乡**, 慢**时**光咖啡**馆**
- Japanese, Thai, Korean, German, Greek, Russian… answers get Chinese characters or English words: 町人文化が **flourish** し, das**馆** daneben, Πρώτα απ' όλα**行动**
- Russian answers get Cyrillic–Latin hybrids: расположены**special**ные

It is reported for many languages in [QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15) and [HF discussion #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), and it also happens on the hosted API. As of 2026-12-06 there is no official fix.

This repo adds one small correction to the logits, computed from the model's own hidden state:

```
p = softmax(D · h + b)        # which language is the model writing right now (24 languages)
logits += β · (A · p)         # push down scripts that this language practically never uses
```

The fix needs no fine-tuning and adds no measurable latency. It uses about 24 MB of VRAM and is one 24 MB file plus a 20-line SGLang patch.

### Results (same server and prompts, correction off → on)

| Test | Off | **On** |
|---|---|---|
| 7 languages × 30 answers (de, es, ja, zh-Hant, th, ko, ru) | 85 / 210 leak | **11 / 210** |
| └ Traditional Chinese / Japanese / Korean / Russian | 22 / 20 / 14 / 7 of 30 | **0 / 1 / 1 / 0** |
| 8 more languages × 10 (fr, vi, hi, ar, el, he, uk, tr) | 21 / 80 | **2 / 80** |
| Traditional Chinese, CyberQ-style, model-card sampling | 28 / 30 with Simplified (393 chars) | **0 / 30** |
| GSM8K, first 200, greedy | 196 | 194 |
| English text, offline | — | KL 0.001, NLL +0.1 % |
| Perplexity in other languages, offline | — | same or better (Thai −8.5 %, Traditional Chinese −5.5 %) |
| Wall time, 210 concurrent answers | 36–37 s | 36–37 s |

Intentional language switches still work: translation zh→en, en→zh-Hant and en→ja; Korean asked in Japanese, with katakana reading; Japanese asked in Chinese; an explicit request for Simplified Chinese; Python with Traditional Chinese comments; CPI/GDP; hanja asked in Korean; English asked in Russian; thinking mode.

### Compared with the other community workarounds

We re-ran each report's own test design on our server, with its own counting rule, with the correction off and on. Their numbers come from their own posts; setups differ, so compare directions, not decimals.

| Test (source) | Their baseline | Their best workaround | Ours, off | **Ours, on** |
|---|---|---|---|---|
| zh-Hant, 30 answers, model-card sampling ([CyberQ](https://cyberq.tw/2026/12/04/qwen4-35b-a3b-real-world-test-16gb/)) | 10/30 with Simplified | system prompt: 5/30 | 28/30 | **0/30** |
| zh-Hant, 10 prompts, temperature 0 (CyberQ) | median 72 Simplified chars | — | 7/10 (30 chars) | **0/10** |
| Taiwanese prompts, Simplified ([LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)) | 13/16 | LoRA: 0/16 | 13/16 | **1/16** |
| Thai, Han characters (LoRA) | 15/16 | LoRA: 0/16 | 10/16 | **1/16** |
| Korean, Han characters (LoRA) | 31/45 | LoRA: 0/45 | 28/45 | **2/45** (one is a legitimate 李成桂) |
| Hungarian business writing, Han ([k3dani](https://docai.hu/en/blog/qwen4-worse-in-hungarian)) | 3/24 | lm_head CJK ×0.7: 0/24 | 3/24 | **1/24** |
| German pro/contra essays, Han (issue #15) | 5/12 | 0/12 | 9/12 | **0/12** |
| Japanese + Chinese prose, Latin words ([HF #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45)) | 35–54 % | — | 21/48 | **4/48** |
| Greek short answers, foreign words (issue #15) | 12–13/50 | script ban + Latin −4: 0–2/50 | 16/50 | **5/50** |
| Russian long texts (issue #15) | 34/51 | context-aware sampler: 3–5/51 | 38/48 | **9/48** |
| German pro/contra essays, English words (issue #15) | 7/12 | LoRA + English penalty: 4/12 (6 words) | 7/12 (37 words) | 8/12 (**8 words**) |

For Latin-word tests we use a strict count: units (ml, cm), all-caps acronyms, Roman numerals and capitalized names are not leaks. With the original rules the counts are: HF #45 30 → 22/48, Greek 19 → 9/50, Russian 39 → 16/48. Raw answers are in [`results/`](results).

**Where this is the best option today:** foreign scripts in any of the 24 languages, with one file and no per-language tuning. Traditional Chinese goes to 0 Simplified characters. Japanese and Chinese also lose most of their English words, which the LoRA does not target.

**Where it is not:**

- English words inside Thai and German text: the number of answers barely moves, although German drops from 37 words to 8.
- Glued Cyrillic–Latin words in Russian, and English words in Greek: rule-based samplers that look at the previous word do better there, e.g. [baguvics' sampler](https://github.com/QwenLM/Qwen4/issues/15).

## Why it happens

Short version: **the model knows which language it is writing; the output layer reads that out wrongly.**

1. **The hidden state knows the language.** A linear probe on the final hidden state, the input to `lm_head`, identifies the language of the text with 99.7 % accuracy across 24 languages. It separates Traditional from Simplified Chinese with 100 % accuracy.
2. **`lm_head` favours Han and ASCII rows.** Mean row norm of `lm_head` by script:

   | Script | Qwen4 mean row norm | relative to Han | Qwen3.6-35B-A3B, relative |
   |---|---|---|---|
   | ASCII (English) | 0.823 | 101 % | 100 % |
   | Han | 0.816 | 100 % | 100 % |
   | Latin with diacritics | 0.751 | 92 % | — |
   | Kana | 0.736 | 90 % | 93 % |
   | Arabic | 0.720 | 88 % | — |
   | Greek | 0.714 | 88 % | — |
   | Hangul | 0.713 | 87 % | — |
   | Cyrillic | 0.709 | 87 % | 91 % |
   | Thai | 0.663 | **81 %** | 91 % |

   A logit is roughly row norm × hidden norm × cosine, so Han and English tokens start with an advantage. The right word often sits at rank 2, just behind its Chinese or English equivalent. HF #45 measured the same rank-2 pattern.
3. **A plain norm fix overshoots.** Scaling every script's rows to the same norm cuts leaks from 85 to 34 of 210, but Japanese starts emitting Hangul and German starts emitting Cyrillic. The correction has to depend on the current language, and that is what the probe provides.

### Ruled out

| Suspect | Why not |
|---|---|
| Quantization (NVFP4, FP8, Q4 GGUF) | All leak; others report BF16 and the hosted API leak too |
| KV cache dtype (FP4 vs BF16) | Same rate |
| MTP speculative decoding | Same with MTP off (LM Studio) |
| SSM state dtype (bf16 vs fp32) | llama.cpp keeps fp32 and still leaks |
| Inference engine | SGLang, vLLM, llama.cpp and MLX all leak |
| N-gram (PLE) embedding table | Scaling its output ×0.5 / ×1.25 / ×1.5 keeps the leak rate at 39–43 %; ×0 breaks the model |
| MoE kernel / expert placement | Single GPU, all experts resident, Marlin on SM120 |
| Sampling | Happens with greedy decoding too |

## How the correction is built

- **Probe `D, b`:** class-balanced logistic regression on 328k final hidden states (2048-dim). The states come from model-written text in 24 languages; sentences that leaked were removed, and Chinese was split into Traditional and Simplified with OpenCC.
- **Penalty `A[token, language]`:** depends only on the token's script class, out of 18 classes: Simplified-only, Simplified forms also valid in Japanese, Traditional-only, shared Han, kana, Hangul, Thai, Cyrillic, Greek, Arabic, Hebrew, Devanagari, Bengali, other scripts, lowercase ASCII words, other ASCII, Latin with diacritics, and neutral.
  - If a language uses a class in at least 0.5 % of its tokens, the penalty is 0.
  - Otherwise the penalty is `log(usage / 0.5 %)`, with a floor of −5. The floor is −3 for lowercase ASCII words, −2 for other ASCII and −3 for Latin with diacritics.
  - The neutral class (punctuation, digits, spaces, partial UTF-8 bytes) is always 0.
- **β = 1.0.**
- **Order inside a script is untouched.** The correction only lowers scripts the current language practically never uses. Because `p` is read from the live hidden state, it follows real switches such as translation or quoting a foreign word.

The 24 languages are ar, bn, de, el, en, es, fa, fr, he, hi, id, it, ja, ko, nl, pl, pt, ru, th, tr, uk, vi, zh_hans and zh_hant.

## Use it

Requirements: SGLang with Qwen4 support (tested on commit `b69214f35e`, [PR #55182](https://github.com/sgl-project/sglang/pull/55182)) and the [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) checkpoint. The official FP8 checkpoint has the same architecture and should work, but we have not measured it.

```bash
python sglang/apply_patch.py /path/to/sglang            # adds ~20 lines to logits_processor.py
LANGFIX_PATH=$PWD/langfix_v3c.pt python -m sglang.launch_server --model-path RadixArk/Qwen4-35B-A3B-NVFP4 ...
```

The server log prints `[LANGFIX] loaded beta= 1.0 k= 24`. Without `LANGFIX_PATH` the patch does nothing. The release patch script was checked to apply and compile on the original SGLang file. The correction code is the same as in the build that produced every number above.

## Reproduce or rebuild for another model

All scripts are in [`scripts/`](scripts). Settings come from environment variables in [`scripts/config.py`](scripts/config.py): `SGLANG_URL`, `SERVED_MODEL`, `QWEN4_MODEL_DIR` and `LANGFIX_WORK`. Some comments and printed labels are in Traditional Chinese.

| Step | Script | Notes |
|---|---|---|
| 1. Measure the problem | `leak_eval.py base`, `newlang_eval.py base` | server without `LANGFIX_PATH` |
| 2. Check the cause (optional) | `wu_norms.py`, `wu_cmp.py` | `lm_head` row norms; comparison with Qwen3.6 needs `Q36_LMHEAD_SHARD`, `Q36_VOCAB` |
| 3. Generate text | `gen_multi.py`, `gen_en_zhs.py` | 24 languages × topics, correction off |
| 4. Clean it | `build_ds.py`, `build_ds_multi.py` | drops leaking sentences; OpenCC for zh-Hant / zh-Hans |
| 5. Capture hidden states | `collect_h.py` | start the server with `LANGFIX_CAPTURE=1`, `--disable-decode-cuda-graph --disable-prefill-cuda-graph` and no speculative decoding |
| 6. Fit | `fit_probe.py`, then `fit_penalty.py` | prints probe accuracy and offline NLL / KL per language |
| 7. Verify | `leak_eval.py`, `newlang_eval.py`, `switch_test.py`, `gsm_eval.py`, `cmp_gen.py` + `cmp_score.py` | server with `LANGFIX_PATH` |

`fit_probe.py` checks the key assumption. If the probe accuracy on a new model is close to 100 %, the model knows the language and this method applies.

The ablation patch in [`sglang/ablation_qwen4_exp.patch`](sglang/ablation_qwen4_exp.patch) adds two experiments: N-gram/PLE scaling and `lm_head` norm equalization. The fix does not need it.

### Test setup

- **Hardware:** one NVIDIA RTX PRO 6000 Blackwell (96 GB).
- **Software:** SGLang `b69214f35e`, checkpoint RadixArk NVFP4.
- **Server settings:** FP4 KV cache (`fp4_e4m3_block16`), `mamba-ssm-dtype bfloat16`, MTP NEXTN 3/1/4.
- **Sampling:** thinking off, temperature 0.7, top_p 0.8, top_k 20, unless a test says otherwise.
- **Leak counting** is in each script. Sample sizes are small, 10–50 answers per cell, so single-digit differences are within noise.

## Limits

- **Only for SGLang.** The correction depends on the hidden state, so it cannot be baked into GGUF weights as is. llama.cpp or LM Studio would need either a low-rank linear approximation merged into `lm_head` or a sampler hook. vLLM needs the same 10 lines in its logits processor.
- **English words are only partly suppressed.** The floor for lowercase English is kept at −3 so that loanwords like *teamwork* survive. That leaves some leaks, mostly in Thai and German.
- **It does not repair weak language skills.** Misspelled native words, like the Hungarian ones reported by k3dani, and wrong facts stay. This fix changes which language the model writes in, not how well it writes in it.
- **Languages outside the 24** may be classified as a neighbour and get penalized. Add them to step 3 and refit.

## Files

| Path | What |
|---|---|
| `langfix_v3c.pt` | the correction: `D` [24, 2048], `b` [24], `A` [248320, 24], `beta`, `langs` |
| `sglang/apply_patch.py`, `sglang/logits_processor.patch` | the SGLang change |
| `sglang/ablation_qwen4_exp.patch` | optional ablation hooks |
| `scripts/` | data, fitting and evaluation |
| `results/` | raw answers: `leak210_*` (7-language test, off / on / norm-equalized) and `community_*` (re-runs of community tests, off / on) |

## License

Apache-2.0, the same as Qwen4-35B-A3B and SGLang.
