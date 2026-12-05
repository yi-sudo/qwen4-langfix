"""Add the language-conditional logit correction to SGLang.

Usage: python apply_patch.py /path/to/sglang      (the repo root that contains python/sglang)

Tested on SGLang commit b69214f35e ("[Feat] Qwen4 day-0 support", PR #55182).
At runtime the patch does nothing unless an environment variable is set:
  LANGFIX_PATH=/path/to/langfix_v3c.pt   -> apply the correction
  LANGFIX_CAPTURE=1                      -> save each prefill's lm_head input to LANGFIX_CAPTURE_FILE
                                            (only needed to fit a new correction; see scripts/collect_h.py)
"""
import sys, pathlib

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
p = root / "python/sglang/srt/layers/logits_processor.py"
s = p.read_text()
if "_LANGFIX" in s:
    sys.exit("already patched")

HEADER = '''

# --- langfix: language-conditional logit correction (https://github.com/yi-sudo/qwen4-langfix) ---
import os as _lf_os
_LANGFIX_CAPTURE = _lf_os.environ.get("LANGFIX_CAPTURE") == "1"
_LANGFIX_CAPTURE_FILE = _lf_os.environ.get("LANGFIX_CAPTURE_FILE", "/dev/shm/langfix_hcap.pt")
_LANGFIX = None
if _lf_os.environ.get("LANGFIX_PATH"):
    import torch as _lf_torch
    _LANGFIX = {k: (v.cuda() if hasattr(v, "cuda") else v)
                for k, v in _lf_torch.load(_lf_os.environ["LANGFIX_PATH"]).items()}
    print("[LANGFIX] loaded beta=", _LANGFIX["beta"], "k=", _LANGFIX["D"].shape[0], flush=True)
'''
HOOK = '''        # --- langfix: capture lm_head input / apply correction (no-op unless enabled) ---
        if _LANGFIX_CAPTURE and hidden_states.shape[0] > 1:
            torch.save(hidden_states.detach().to("cpu", torch.bfloat16), _LANGFIX_CAPTURE_FILE)
        if _LANGFIX is not None and hidden_states.shape[-1] == _LANGFIX["D"].shape[1]:
            _z = hidden_states.float() @ _LANGFIX["D"].t() + _LANGFIX["b"]
            _p = torch.softmax(_z, dim=-1)                 # language probabilities, [N, K]
            _corr = _p @ _LANGFIX["A"].t()                 # A is [V, K] -> correction [N, V]
            logits[..., : _corr.shape[-1]] += (_LANGFIX["beta"] * _corr).to(logits.dtype)
'''
a1 = "\nclass SamplingMaskStatus(IntEnum):"
a2 = '        _trace_e2e_logits("lm_head_returned", logits_shape=tuple(logits.shape))\n'
assert s.count(a1) == 1 and s.count(a2) == 1, "anchor not found: SGLang version differs, apply the change by hand (see README)"
s = s.replace(a1, HEADER + a1).replace(a2, HOOK + a2)
p.write_text(s)
print("patched", p)
