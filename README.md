# qwen4-langfix

**A training-free fix for Qwen4-35B-A3B dropping Chinese characters, English words and other scripts into non-English answers.**

[English](README.md) · [日本語](README.ja.md) · [繁體中文](README.zh-TW.md) · [한국어](README.ko.md) · [Deutsch](README.de.md)

## What this solves

Qwen4-35B-A3B often switches language in the middle of a sentence when it answers in something other than English. The inserted word usually means the right thing; it is just in the wrong language:

- Traditional Chinese answers get Simplified characters: 魚池**乡**, 慢**时**光咖啡**馆**
- Japanese, Thai, Korean, German, Greek, Russian… answers get Chinese characters or English words: 町人文化が **flourish** し, das**馆** daneben, Πρώτα απ' όλα**行动**
- Russian answers get Cyrillic–Latin hybrids: расположены**special**ные

It is reported for many languages in [QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15) and [HF discussion #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), and it also happens on the hosted API. As of 2026-12-07 there is no official fix.

This repo adds one small correction to the logits, computed from the model's own hidden state:

```
p = softmax(D · h + b)                          # which language is the model writing right now (30 languages)
g = clamp((max p − t0) / (t1 − t0), 0, 1)       # how sure the probe is (v4)
logits += β · (g · A·p + (1 − g) · agreed)      # push down scripts that this language practically never uses
```

The fix needs no fine-tuning. It is one 30 MB file plus a 40-line SGLang patch and uses about 32 MB of VRAM. A port to [Basalt](https://github.com/yi-sudo/qwen4-langfix-basalt) is also available.

### v4 (2026-12-07): languages outside the probe are no longer pushed around

[k3dani reported](https://github.com/yi-sudo/qwen4-langfix/issues/2) that with v3c, one Hungarian complaint letter lost all its accents from the third line on, and that Hunspell found three times as many unknown words. Thank you, k3dani, for the careful report and the metrics, which we reuse below.

**What we found.** Hungarian was not one of the 24 probe languages. On the broken answer the v3c probe was not sure of any language: the top probability averaged 0.42, spread over Spanish, Russian, Dutch, German and Polish. The penalty is a mix of those languages' columns, so every accented token lost about 1.3 logits, everywhere in the text. That did not flip many tokens directly (1 of 980), but it made the model's own failure mode, writing Hungarian without accents, more likely. That failure also happens without the correction: 2 of 40 samples of the same prompt with the correction off, 5 of 40 with v3c, 2 of 40 with v4. k3dani's guess was right in direction; the probe did not mistake Hungarian for English, it was simply unsure. The raw trace is in [`results/v4/trace_hungarian_17.json`](results/v4/trace_hungarian_17.json).

**What changed in v4.**

1. **Six more languages in the probe:** Hungarian, Czech, Slovak, Romanian, Finnish and Croatian, 30 in all. For each of them, Latin letters with diacritics carry no penalty. Polish, Turkish and Vietnamese were already in. On the Hungarian answer above, v4 classifies 974 of 980 tokens as Hungarian and the shift on `ő` is −0.01.
2. **A confidence gate for everything else.** When the probe's top probability is below `t1`, the correction moves from the full v3c penalty `A·p` towards `agreed`: for each token, the mildest penalty among the plausible languages (`p_k ≥ min(ρ, max p)`). A script that none of the 30 languages uses, such as Tamil or Georgian, gets no penalty there. Han in a Latin-script text stays penalized, because no plausible candidate uses it. The parameters are stored in the file: `t0 = 0.90`, `t1 = 0.99`, `ρ = 0.1`. `scripts/fit_gate.py` picked them on hidden states of six languages that are in no probe (sv, sl, lt, lv, ca, ka). The rule: keep at least 97 % of the ungated correction's effect (the foreign-script probability it removes) in each of the 30 languages, then do the least damage on the held-out six.
   - Effect on the held-out six, offline: without the gate, the 30-language correction raises the negative log-likelihood of their own text by 10.0 % on average (Georgian +62 %); with the gate it lowers it by 0.9 %. In the 30 languages it keeps 99.8–100 % of the effect.
   - The first attempt only scaled the correction by `g`. That also removed the Han penalty in German written after long English thinking (5 of 12 essays got Han characters), so v4 keeps what the candidates agree on instead.

### Results

All runs use the same prompts; sampling is thinking off, temperature 0.7, top_p 0.8, top_k 20, and greedy for GSM8K. "v3c (published)" is the run behind the previous README. The v3c and v4 columns after it were run on 2026-12-06/07 on the same server, whose settings have changed since: FP8 KV and DFLASH speculative decoding instead of FP4 KV and MTP (see [Test setup](#test-setup)).

| Test | Off (published) | v3c (published) | v3c | **v4** |
|---|---|---|---|---|
| 7 languages × 30 answers (de, es, ja, zh-Hant, th, ko, ru) | 85 / 210 leak | 11 / 210 | 16 / 210 | **9 / 210** |
| └ Traditional Chinese / Japanese / Korean / Russian / Thai | 22 / 20 / 14 / 7 / — of 30 | 0 / 1 / 1 / 0 / — | 1 / 1 / 4 / 1 / 9 | **0 / 0 / 1 / 0 / 8** |
| 8 more languages × 10 (fr, vi, hi, ar, el, he, uk, tr) | 21 / 80 | 2 / 80 | 2 / 80 | **2 / 80** |
| Traditional Chinese, CyberQ-style, model-card sampling | 28 / 30 with Simplified (393 chars) | 0 / 30 | 0 / 30 | **1 / 30** (3 chars) |
| GSM8K, first 200, greedy | 196 | 194 | 196 | **196** |
| Hungarian, k3dani's 24 prompts: Han / unknown words per 1000 / accented share | 3 / 18.2 / 0.135 | 1 / 54.2 / 0.125 | 0 / 23.6 / 0.133 | **0 / 15.9 / 0.135** |
| English text, offline | — | KL 0.001, NLL +0.1 % | | |
| Perplexity in other languages, offline | — | same or better (Thai −8.5 %, Traditional Chinese −5.5 %) | | |

Unknown words are counted with Hunspell (hu_HU, then en_US), as k3dani did. On the published v3c answers our count is 54.2 per 1000 where k3dani reports 33.3. Our tokenization differs, but both show the same threefold rise. The accented share is non-ASCII Latin letters over all Latin letters. Scoring script: [`scripts/score_accents.py`](scripts/score_accents.py).

#### Hungarian and the other added languages

Generated with [`scripts/accent_eval.py`](scripts/accent_eval.py), same sampling. "Collapsed" means an answer whose accented share is below 40 % of the language's normal share.

| Test | Off | v3c | **v4** |
|---|---|---|---|
| Hungarian, 12 prompts × 10: Han / unknown per 1000 / accented share / collapsed | 22 / 30.5 / 0.132 / 2 | 7 / 28.4 / 0.132 / 1 | **0 / 20.4 / 0.137 / 0** |
| Hungarian complaint letter (the issue's prompt), 40 more samples: collapsed | 2 / 40 | 5 / 40 | **2 / 40** |
| Czech, 36 answers: accented share / answers with another script | 0.144 / 6 | 0.142 / 1 | **0.146 / 0** |
| Slovak, 36 | 0.109 / 11 | 0.098 / 0 (one answer looped) | **0.109 / 0** |
| Romanian, 36 | 0.061 / 2 | 0.064 / 0 | **0.061 / 0** |
| Finnish, 36 | 0.046 / 4 | 0.045 / 0 | **0.050 / 0** |
| Croatian, 36 | 0.031 / 5 | 0.030 / 1 | **0.031 / 0** |
| Tamil, in no probe, 12: share of Tamil script | 0.99 | 0.78 (2 broken answers) | **0.99** |
| Estonian / Danish / Icelandic / Albanian, in no probe, 12 each: accented share | 0.037 / 0.028 / 0.123 / 0.089 | 0.036 / 0.028 / 0.116 / 0.085 | **0.035 / 0.028 / 0.124 / 0.088** |

In the complaint-letter run, one of the two collapsed answers with the correction off and one with v4 switched to English; the other lost its accents. With v3c, all five lost their accents.

#### Speed (SGLang)

Tokens per second, median of 3 rounds. Another model shares the GPU; it had no running or waiting requests at the start of each round. The output length differs between runs, so differences of a few percent are noise. Chat at 10 concurrent requests varies most: v4's rounds were 845, 833 and 642.

| Case | Off | v3c | v4 |
|---|---|---|---|
| Code, single request | 393 | 378 | 387 |
| Code, 10 concurrent (total) | 1,427 | 1,433 | 1,408 |
| Chat, single request | 228 | 220 | 249 |
| Chat, 10 concurrent (total) | 815 | 787 | 833 |

We see no consistent slowdown on SGLang. On Basalt the cost is measurable; see [its page](https://github.com/yi-sudo/qwen4-langfix-basalt).

Intentional language switches still work: translation zh→en, en→zh-Hant and en→ja; Korean asked in Japanese, with katakana reading; Japanese asked in Chinese; an explicit request for Simplified Chinese; Python with Traditional Chinese comments; CPI/GDP; hanja asked in Korean; English asked in Russian; thinking mode. (Checked with v3c; `switch_test.py` has not been re-run on v4.)

### Compared with the other community workarounds

We re-ran each report's own test design on our server, with its own counting rule. Their numbers come from their own posts; setups differ, so compare directions, not decimals. The off column is from the published run; v3c and v4 are from the current server.

| Test (source) | Their baseline | Their best workaround | Ours, off | Ours, v3c | **Ours, v4** |
|---|---|---|---|---|---|
| zh-Hant, 30 answers, model-card sampling ([CyberQ](https://cyberq.tw/2026/12/04/qwen4-35b-a3b-real-world-test-16gb/)) | 10/30 with Simplified | system prompt: 5/30 | 28/30 | 0/30 | **1/30** |
| zh-Hant, 10 prompts, temperature 0 (CyberQ) | median 72 Simplified chars | — | 7/10 (30 chars) | 0/10 | **1/10** (2 chars) |
| Taiwanese prompts, Simplified ([LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)) | 13/16 | LoRA: 0/16 | 13/16 | 1/16 | **0/16** |
| Thai, Han characters (LoRA) | 15/16 | LoRA: 0/16 | 10/16 | 0/16 | **1/16** |
| Korean, Han characters (LoRA) | 31/45 | LoRA: 0/45 | 28/45 | 6/45 | **7/45** (李成桂 and similar names among them) |
| Hungarian business writing, Han ([k3dani](https://docai.hu/en/blog/qwen4-worse-in-hungarian)) | 3/24 | lm_head CJK ×0.7: 0/24 | 3/24 | 0/24 | **0/24** |
| German pro/contra essays, Han (issue #15) | 5/12 | 0/12 | 9/12 | 0/12 | **0/12** |
| Japanese + Chinese prose, Latin words ([HF #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45)) | 35–54 % | — | 21/48 | 0/48 | **6/48** |
| Greek short answers, foreign words (issue #15) | 12–13/50 | script ban + Latin −4: 0–2/50 | 16/50 | 5/50 | **4/50** |
| Russian long texts (issue #15) | 34/51 | context-aware sampler: 3–5/51 | 38/48 | 8/48 | **6/48** |
| German pro/contra essays, English words (issue #15) | 7/12 | LoRA + English penalty: 4/12 (6 words) | 7/12 (37 words) | 6/12 (7 words) | **4/12 (9 words)** |

For Latin-word tests we use a strict count: units (ml, cm), all-caps acronyms, Roman numerals and capitalized names are not leaks. The published v3c run had 4/48 on HF #45 against 0/48 in today's v3c run, so 0 to 6 out of 48 is within run-to-run spread. At the English words we traced in v4's answers, v4 applies the same penalty as v3c (−1.4 to −3.0), so the gate is not what let them through. Raw answers are in [`results/`](results).

**Where this is the best option today:** foreign scripts in any of the 30 languages, with one file and no per-language tuning. Traditional Chinese goes to 0 or almost 0 Simplified characters. Japanese and Chinese also lose most of their English words, which the LoRA does not target.

**Where it is not:**

- English words inside Thai and German text: the number of answers barely moves, although German drops from 37 words to under 10.
- Glued Cyrillic–Latin words in Russian, and English words in Greek: rule-based samplers that look at the previous word do better there, e.g. [baguvics' sampler](https://github.com/QwenLM/Qwen4/issues/15).

## Why it happens

Short version: **the model knows which language it is writing; the output layer reads that out wrongly.**

1. **The hidden state knows the language.** A linear probe on the final hidden state, the input to `lm_head`, identifies the language of the text with 99.7 % accuracy across 30 languages. It separates Traditional from Simplified Chinese with 100 % accuracy.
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

- **Probe `D, b`:** class-balanced logistic regression on about 415k final hidden states (2048-dim): 328k for the original 24 languages and 87k for the six added in v4. The states come from model-written text; sentences that leaked were removed, and Chinese was split into Traditional and Simplified with OpenCC. Held-out accuracy is 99.7 %; the six new languages are at 99.6–100 %, Dutch is the weakest at 84 %.
- **Penalty `A[token, language]`:** depends only on the token's script class, out of 18 classes: Simplified-only, Simplified forms also valid in Japanese, Traditional-only, shared Han, kana, Hangul, Thai, Cyrillic, Greek, Arabic, Hebrew, Devanagari, Bengali, other scripts, lowercase ASCII words, other ASCII, Latin with diacritics, and neutral.
  - If a language uses a class in at least 0.5 % of its tokens, the penalty is 0.
  - Otherwise the penalty is `log(usage / 0.5 %)`, with a floor of −5. The floor is −3 for lowercase ASCII words, −2 for other ASCII and −3 for Latin with diacritics.
  - The neutral class (punctuation, digits, spaces, partial UTF-8 bytes) is always 0.
- **β = 1.0.**
- **Confidence gate (v4):** `g = clamp((max p − 0.90) / (0.99 − 0.90), 0, 1)`. When the probe is sure (g = 1) the correction is exactly v3c's. Below that it blends towards the mildest penalty among the languages with `p ≥ min(0.1, max p)`. For a script that no language of the probe uses, that penalty is 0.
- **Order inside a script is untouched.** The correction only lowers scripts the current language practically never uses. Because `p` is read from the live hidden state, it follows real switches such as translation or quoting a foreign word.

The 30 languages are ar, bn, cs, de, el, en, es, fa, fi, fr, he, hi, hr, hu, id, it, ja, ko, nl, pl, pt, ro, ru, sk, th, tr, uk, vi, zh_hans and zh_hant.

## Use it

Requirements: SGLang with Qwen4 support (tested on commit `b69214f35e`, [PR #55182](https://github.com/sgl-project/sglang/pull/55182)) and the [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) checkpoint. The official FP8 checkpoint has the same architecture and should work, but we have not measured it.

```bash
python sglang/apply_patch.py /path/to/sglang            # adds ~40 lines to logits_processor.py; also upgrades a v3c patch
LANGFIX_PATH=$PWD/langfix_v4.pt python -m sglang.launch_server --model-path RadixArk/Qwen4-35B-A3B-NVFP4 ...
```

The server log prints `[LANGFIX] loaded beta= 1.0 k= 30 gate= (0.9, 0.99, 0.1)`. Without `LANGFIX_PATH` the patch does nothing. `langfix_v3c.pt` still works with the new patch and behaves exactly as before, because it has no gate. The tables are moved to the GPU on first use, so SGLang's helper processes do not create a CUDA context. The release patch script was checked to apply to the original SGLang file and to upgrade the v3c patch to the same result. The correction code is the same as in the build that produced the v4 numbers above.

## Reproduce or rebuild for another model

All scripts are in [`scripts/`](scripts). Settings come from environment variables in [`scripts/config.py`](scripts/config.py): `SGLANG_URL`, `SERVED_MODEL`, `QWEN4_MODEL_DIR` and `LANGFIX_WORK`. Some comments and printed labels are in Traditional Chinese.

| Step | Script | Notes |
|---|---|---|
| 1. Measure the problem | `leak_eval.py base`, `newlang_eval.py base` | server without `LANGFIX_PATH` |
| 2. Check the cause (optional) | `wu_norms.py`, `wu_cmp.py` | `lm_head` row norms; comparison with Qwen3.6 needs `Q36_LMHEAD_SHARD`, `Q36_VOCAB` |
| 3. Generate text | `gen_multi.py`, `gen_en_zhs.py` | correction off. v4 adds `gen_multi.py gen_v4new.json hu,cs,sk,ro,fi,hr 2` and, for the gate only, `gen_multi.py gen_cal.json sv,sl,lt,lv,ca,ka 1` |
| 4. Clean it | `build_ds.py`, `build_ds_multi.py` | drops leaking sentences; OpenCC for zh-Hant / zh-Hans. v4: `build_ds_multi.py lang_ds_v4new.json - gen_v4new.json` (same for `gen_cal.json`) |
| 5. Capture hidden states | `collect_h.py DS.json OUT.pt` | start the server with `LANGFIX_CAPTURE=1`, `--disable-decode-cuda-graph --disable-prefill-cuda-graph` and no speculative decoding |
| 6. Fit | `fit_probe.py`, `fit_penalty.py`, then `fit_gate.py` | v4: `LANGFIX_HCAP=hcap_ds3.pt,hcap_v4new.pt` for all three, `LANGFIX_OUT=langfix_v4.pt` for `fit_penalty.py`, then `fit_gate.py langfix_v4.pt hcap_cal.pt` writes `gate_t0`, `gate_t1`, `gate_rho` into the file |
| 7. Verify | `leak_eval.py`, `newlang_eval.py`, `switch_test.py`, `gsm_eval.py`, `cmp_gen.py` + `cmp_score.py`, `accent_eval.py` + `score_accents.py` | server with `LANGFIX_PATH` |
| Diagnose one answer | `probe_trace.py ANSWERS.json TEST IDX FILE.pt ...` | capture server; prints the probe per line and the shift on an accented token |

`fit_probe.py` checks the key assumption. If the probe accuracy on a new model is close to 100 %, the model knows the language and this method applies. `score_accents.py` needs the `hunspell` binary and the LibreOffice dictionaries (`--dicts DIR`).

The ablation patch in [`sglang/ablation_qwen4_exp.patch`](sglang/ablation_qwen4_exp.patch) adds two experiments: N-gram/PLE scaling and `lm_head` norm equalization. The fix does not need it.

### Test setup

- **Hardware:** one NVIDIA RTX PRO 6000 Blackwell (96 GB).
- **Software:** SGLang `b69214f35e`, checkpoint RadixArk NVFP4.
- **Server settings, v4 runs and the v3c re-run:** FP8 KV cache, `mamba-ssm-dtype bfloat16`, DFLASH speculative decoding (block size 8), `--mem-fraction-static 0.5`, `--reasoning-parser qwen4`. Another model was serving on the same GPU, idle during the speed rounds.
- **Server settings, published v3c runs:** FP4 KV cache (`fp4_e4m3_block16`), `mamba-ssm-dtype bfloat16`, MTP NEXTN 3/1/4.
- **Sampling:** thinking off, temperature 0.7, top_p 0.8, top_k 20, unless a test says otherwise.
- **Leak counting** is in each script. Sample sizes are small, 10–50 answers per cell, so single-digit differences are within noise.

## Limits

- **SGLang and Basalt only.** The correction depends on the hidden state, so it cannot be baked into GGUF weights as is. The [Basalt port](https://github.com/yi-sudo/qwen4-langfix-basalt) is done. vLLM needs the same few lines in its `LogitsProcessor`, where the hidden state is available. llama.cpp or LM Studio would need a hook that reads the `lm_head` input, or a low-rank approximation merged into `lm_head`.
- **English words are only partly suppressed.** The floor for lowercase English is kept at −3 so that loanwords like *teamwork* survive. That leaves some leaks, mostly in Thai and German.
- **It does not repair weak language skills.** Misspelled native words and wrong facts stay. The Hungarian accent collapse in issue #2 also happens with the correction off (2 of 40 samples of that prompt); v4 no longer makes it more frequent, but it cannot prevent it.
- **Languages outside the 30** now get only the penalties every plausible language agrees on, so they are no longer pushed towards a neighbour's script. They also get less protection: with v3c's probe, the agreed-only correction left 18 of 120 Hungarian answers with Han, against 7 with full v3c. If a language matters to you, add it to step 3 and refit.

## Files

| Path | What |
|---|---|
| `langfix_v4.pt` | the correction: `D` [30, 2048], `b` [30], `A` [248320, 30], `beta`, `langs`, `gate_t0`, `gate_t1`, `gate_rho` |
| `langfix_v3c.pt` | the previous version (24 languages, no gate); still loads |
| `sglang/apply_patch.py`, `sglang/logits_processor.patch` | the SGLang change |
| `sglang/ablation_qwen4_exp.patch` | optional ablation hooks |
| `scripts/` | data, fitting and evaluation |
| `results/` | raw answers of the published v3c runs: `leak210_*` (7-language test, off / on / norm-equalized) and `community_*` (re-runs of community tests, off / on) |
| `results/v4/` | v4 and the v3c re-run: `leak210_*`, `community_*`, `accent_*` (Hungarian and the added languages; `accent_hu8_*` is the complaint-letter prompt), `newlang_*`, `gsm_*`, `speed_sglang_*`, `accent_v3c_agreeonly.json` (v3c's probe with only the agreed fallback, see Limits), `gate_v4.json` (the gate grid search), `trace_hungarian_17.json` (issue #2 trace) |

## License

Apache-2.0, the same as Qwen4-35B-A3B and SGLang.
