#!/usr/bin/env python3
"""
Auto-load Flint model into LM Studio at startup.

Waits for LM Studio API to be ready, then loads Flint with optimal parameters.
"""

import json
import sys
import time
import urllib.request
import urllib.error

LMSTUDIO_URL = "http://127.0.0.1:1234"
MODEL = "recursivesi/flint"
CONTEXT = 65536  # 64K, aligned to validated config


def wait_for_lmstudio(timeout=300):
    """Wait for LM Studio API to be ready."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(f"{LMSTUDIO_URL}/v1/models", timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def is_model_loaded():
    try:
        with urllib.request.urlopen(f"{LMSTUDIO_URL}/api/v1/models", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for m in data.get("models", []):
                if m.get("key") == MODEL and m.get("loaded_instances"):
                    return True
    except Exception:
        pass
    return False


def load_model():
    payload = json.dumps({
        "model": MODEL,
        "context_length": CONTEXT,
        "offload_kv_cache_to_gpu": True,
        "parallel": 1,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{LMSTUDIO_URL}/api/v1/models/load",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        return result.get("status") == "loaded"


def main():
    print(f"Waiting for LM Studio at {LMSTUDIO_URL}...", flush=True)
    if not wait_for_lmstudio():
        print("LM Studio did not start within 300s. Exiting.", flush=True)
        sys.exit(1)

    if is_model_loaded():
        print(f"{MODEL} is already loaded.", flush=True)
        sys.exit(0)

    print(f"Loading {MODEL} with context={CONTEXT}, KV offload ON, parallel=1...", flush=True)
    start = time.time()
    if load_model():
        print(f"Model loaded in {time.time() - start:.1f}s.", flush=True)
        sys.exit(0)
    else:
        print("Failed to load model.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
