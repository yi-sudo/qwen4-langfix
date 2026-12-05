"""Shared settings. Override with environment variables."""
import os

SGLANG_URL = os.environ.get("SGLANG_URL", "http://127.0.0.1:30000")       # SGLang server (OpenAI-compatible + /generate)
SERVED_MODEL = os.environ.get("SERVED_MODEL", "qwen4-35b-a3b-nvfp4")       # --served-model-name of the server
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", "Qwen4-35B-A3B-NVFP4")      # local checkpoint (lm_head + tiktoken.model)
WORK_DIR = os.environ.get("LANGFIX_WORK", ".")                            # where datasets / fitted files are written
CAPTURE_FILE = os.environ.get("LANGFIX_CAPTURE_FILE", "/dev/shm/langfix_hcap.pt")  # written by the patched server in capture mode
