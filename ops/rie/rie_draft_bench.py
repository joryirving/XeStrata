#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""RIE drafter bench: decode quality-of-content for the MTP vs DFlash2 comparison.

rie_bench.py's filler text is fine for prefill/slot numbers but says nothing
about a speculative drafter: acceptance is content-driven (prose is easy, code
and arithmetic are hard), so the three-way arm (off / mtp / dflash2) needs
fixed realistic prompts per class and enough generated tokens for the
acceptance statistics to mean something.

    python3 ops/rie/rie_draft_bench.py --url http://127.0.0.1:18080 \
        --arm mtp --out draft-mtp.json [--reps 3]

Interleave arms (off, mtp, dflash2, off, ...) across reps to dodge the drift
sag: absolute tok/s are only comparable inside one fresh window, but paired
per-class ratios survive the sag.  The engine's per-request acceptance is NOT
in the HTTP response - grab the incremental pod log between arms:

    kubectl -n llm logs <pod> --since=<arm-start> | grep -Ei 'draft|accept'
"""
import argparse
import json
import statistics
import time
import urllib.request

# Fixed prompts, one per class. Kept short on purpose (the drafter's behavior
# at steady-state decode is the subject; cold prefill is measured separately by
# rie_bench.py). temperature stays 1.0 to match the canonical bench regime.
TASKS = {
    "prose": (
        "Write the opening chapter of a novel (about 600 words) about a lighthouse "
        "keeper on the coast of Maine who starts receiving letters addressed to her "
        "from the sea itself. Give it a distinct voice, concrete sensory detail, and "
        "end on a turn."
    ),
    "code": (
        "Write a complete, production-quality Python module implementing an LRU cache "
        "with a per-entry TTL, thread-safe, with type hints, docstrings, and a small "
        "pytest suite at the bottom. No external dependencies. Explain any non-obvious "
        "concurrency decisions in comments."
    ),
    "reasoning": (
        "Solve step by step. (1) A train leaves City A for City B at 60 km/h; one hour "
        "later a second train leaves City B for City A at 80 km/h; the cities are 420 km "
        "apart. When and where do they meet? (2) Prove that among any 13 integers there "
        "are two whose difference is divisible by 12. (3) A cube of side 5 is painted and "
        "cut into unit cubes; how many cubes have paint on exactly two faces? Show all "
        "reasoning."
    ),
}


def gen(url, model, prompt, max_tokens, timeout=600):
    """One streaming generation; returns (decode_tps, ttft_s, completion_tokens)."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "stream": True,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    ttft = None
    toks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            for ch in chunk.get("choices", []):
                piece = ch.get("delta") or {}
                text = piece.get("content") or piece.get("reasoning_content")
                if text:
                    if ttft is None:
                        ttft = time.monotonic() - start
                    toks += 1
    wall = time.monotonic() - start
    decode = toks / max(wall - (ttft or 0.0), 1e-6)
    return round(decode, 1), round(ttft or 0.0, 1), toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--arm", required=True, help="label for this drafter configuration")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=600)
    a = ap.parse_args()

    model = a.model
    if model is None:
        with urllib.request.urlopen(a.url.rstrip("/") + "/v1/models", timeout=30) as r:
            model = json.load(r)["data"][0]["id"]

    out = {"arm": a.arm, "model": model, "max_tokens": a.max_tokens, "rows": []}
    for rep in range(a.reps):
        for name in ("prose", "code", "reasoning"):  # rotate order via rep to decorrelate
            cls = ("prose", "code", "reasoning")[(rep + list(TASKS).index(name)) % 3]
            decode, ttft, toks = gen(a.url, model, TASKS[cls], a.max_tokens)
            out["rows"].append({"rep": rep + 1, "class": cls, "decode_tps": decode,
                                "ttft_s": ttft, "tokens": toks})
            print(f"{a.arm} rep {rep + 1} {cls:9s}: {decode:5.1f} t/s "
                  f"({toks} tok, ttft {ttft:.1f}s)", flush=True)
        time.sleep(2)

    print(f"\n{a.arm} summary (mean decode t/s by class):")
    for cls in TASKS:
        vals = [r["decode_tps"] for r in out["rows"] if r["class"] == cls]
        if vals:
            out.setdefault("summary", {})[cls] = round(statistics.mean(vals), 1)
            print(f"  {cls:9s}: {statistics.mean(vals):5.1f}")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
