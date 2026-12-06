"""Add the language-conditional logit correction to SGLang.

Usage: python apply_patch.py /path/to/sglang      (the repo root that contains python/sglang)

Tested on SGLang commit b69214f35e ("[Feat] Qwen4 day-0 support", PR #55182).
At runtime the patch does nothing unless an environment variable is set:
  LANGFIX_PATH=/path/to/langfix_v4.pt    -> apply the correction (v4 files carry a confidence gate; v3c files work too)
  LANGFIX_CAPTURE=1                      -> save each prefill's lm_head input to LANGFIX_CAPTURE_FILE
                                            (only needed to fit a new correction; see scripts/collect_h.py)
"""
import sys, pathlib

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
p = root / "python/sglang/srt/layers/logits_processor.py"
s = p.read_text()
if "_LANGFIX_GATE" in s:
    sys.exit("already patched")

HEADER = '''

# --- langfix: language-conditional logit correction (https://github.com/yi-sudo/qwen4-langfix) ---
import os as _lf_os
_LANGFIX_CAPTURE = _lf_os.environ.get("LANGFIX_CAPTURE") == "1"
_LANGFIX_CAPTURE_FILE = _lf_os.environ.get("LANGFIX_CAPTURE_FILE", "/dev/shm/langfix_hcap.pt")
_LANGFIX = None
_LANGFIX_GATE = None
if _lf_os.environ.get("LANGFIX_PATH"):
    import torch as _lf_torch
    # kept on the CPU here and moved to the GPU on first use: no CUDA context in processes that never run the model
    _LANGFIX = dict(_lf_torch.load(_lf_os.environ["LANGFIX_PATH"], map_location="cpu"))
    if "gate_t0" in _LANGFIX:   # v4: when the probe is unsure, keep only what the candidate languages agree on
        _LANGFIX_GATE = (float(_LANGFIX["gate_t0"]), float(_LANGFIX["gate_t1"]), float(_LANGFIX["gate_rho"]))
        _LANGFIX["U"], _LANGFIX["inv"] = _lf_torch.unique(_LANGFIX["A"], dim=0, return_inverse=True)  # A: per script class
        _LANGFIX["claimed"] = _LANGFIX["U"].amax(-1) >= 0      # some language uses this script
    print("[LANGFIX] loaded beta=", _LANGFIX["beta"], "k=", _LANGFIX["D"].shape[0], "gate=", _LANGFIX_GATE, flush=True)
'''
HOOK = '''        # --- langfix: capture lm_head input / apply correction (no-op unless enabled) ---
        if _LANGFIX_CAPTURE and hidden_states.shape[0] > 1:
            torch.save(hidden_states.detach().to("cpu", torch.bfloat16), _LANGFIX_CAPTURE_FILE)
        if _LANGFIX is not None and hidden_states.shape[-1] == _LANGFIX["D"].shape[1]:
            if _LANGFIX["D"].device != hidden_states.device:
                for _k, _v in list(_LANGFIX.items()):
                    if hasattr(_v, "to"):
                        _LANGFIX[_k] = _v.to(hidden_states.device)
            _z = hidden_states.float() @ _LANGFIX["D"].t() + _LANGFIX["b"]
            _p = torch.softmax(_z, dim=-1)                 # language probabilities, [N, K]
            _corr = _p @ _LANGFIX["A"].t()                 # A is [V, K] -> correction [N, V]
            if _LANGFIX_GATE is not None:                  # g·A·p + (1 - g)·agreed, g = clamp((max p - t0) / (t1 - t0), 0, 1)
                _t0, _t1, _rho = _LANGFIX_GATE
                _pm = _p.amax(-1, keepdim=True)
                _g = ((_pm - _t0) / (_t1 - _t0)).clamp(0, 1)
                _ok = (_p >= _pm.clamp(max=_rho)).float().log()            # plausible languages 0, others -inf
                _m = (_LANGFIX["U"][None] + _ok[:, None, :]).amax(-1)      # mildest candidate penalty per class
                _m = torch.where(_LANGFIX["claimed"][None], _m, torch.zeros_like(_m))
                _corr = _g * _corr + (1 - _g) * _m[:, _LANGFIX["inv"]]
            logits[..., : _corr.shape[-1]] += (_LANGFIX["beta"] * _corr).to(logits.dtype)
'''
# the v3c version of this patch (no gate): replaced by this one
V3C_HEADER_TAIL = '''    print("[LANGFIX] loaded beta=", _LANGFIX["beta"], "k=", _LANGFIX["D"].shape[0], flush=True)
'''
V3C_HOOK_P = "            _p = torch.softmax(_z, dim=-1)                 # language probabilities, [N, K]\n"
if "_LANGFIX" in s:
    assert s.count(V3C_HEADER_TAIL) == 1 and s.count(V3C_HOOK_P) == 1, "an edited langfix patch: apply the change by hand"
    i = s.index("\n\n# --- langfix: language-conditional logit correction"); j = s.index(V3C_HEADER_TAIL) + len(V3C_HEADER_TAIL)
    s = s[:i] + s[j:]
    i = s.index("        # --- langfix: capture lm_head input / apply correction"); j = s.index(V3C_HOOK_P)
    j = s.index("\n", s.index("logits[..., : _corr.shape[-1]]", j)) + 1
    s = s[:i] + s[j:]
    print("upgrading the v3c patch")
a1 = "\nclass SamplingMaskStatus(IntEnum):"
a2 = '        _trace_e2e_logits("lm_head_returned", logits_shape=tuple(logits.shape))\n'
assert s.count(a1) == 1 and s.count(a2) == 1, "anchor not found: SGLang version differs, apply the change by hand (see README)"
s = s.replace(a1, HEADER + a1).replace(a2, HOOK + a2)
p.write_text(s)
print("patched", p)
