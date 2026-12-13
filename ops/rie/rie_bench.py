#!/usr/bin/env python3
"""RIE benchmark: prefill ladder, decode, and delivered-throughput concurrency.

Measures against an OpenAI-compatible endpoint WITHOUT any fallback routing
(pass the pod's ClusterIP/port-forward directly). Delivered throughput is
tokens/wall-second across simultaneous streams, never a sum of per-request rates.

stdlib only. Engine-reported timings are recorded when the response carries
timings (llama.cpp/strata/xestrata extensions vary); wall-clock is authoritative.

  port-forward first: kubectl -n llm port-forward svc/qwen4-35b-rie 18080:8080
  python3 rie_bench.py --url http://127.0.0.1:18080 --mode quick
  python3 rie_bench.py --url http://127.0.0.1:18080 --mode full --json out.json
"""
import argparse
import json
import string
import sys
import time
import urllib.request
import uuid
import zlib

FILLER_ALPHABET = (string.ascii_letters + string.digits + " .,;:!?'-")
SALT = ""                       # --salt appends a per-process nonce: busts the engine's
                                # prefix cache so prefill absolutes are honest. Warm-tag
                                # repeats inflate prefill t/s by >10x (measured 2026-12-13:
                                # cold ~925 vs repeat 25900 at 11K).


def filler(n_chars: int, tag: str) -> str:
    """Deterministic pseudo-random filler (crc32-seeded PRNG: matched prompts across arms)."""
    seed = zlib.crc32((tag + SALT).encode()) | 1
    alpha = FILLER_ALPHABET.encode()
    na = len(alpha)
    out = bytearray()
    while len(out) < n_chars:
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(alpha[(seed >> 8) % na])
        if len(out) % 64 == 0:                       # word-ish breaks keep tokenization stable-ish
            seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
            out.append(alpha[(seed >> 8) % na])
    return out[:n_chars].decode()


PROMPT_TAIL = ")Summarise the text above in five sentences."


def post(url: str, payload: dict, timeout: float = 1800):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read())
    return body, time.monotonic() - t0


def post_stream(url: str, payload: dict, timeout: float = 1800):
    """Streamed POST; returns (completion_tokens_seen, ttft, wall, engine_usage).
    Requests usage in the final chunk; servers that reject the field retry without."""
    payload = dict(payload)
    payload["stream_options"] = {"include_usage": True}
    try:
        return _stream(url, payload, timeout)
    except urllib.error.HTTPError as e:
        if e.code != 400:
            raise
        payload.pop("stream_options")
        return _stream(url, payload, timeout)


def _stream(url: str, payload: dict, timeout: float = 1800):
    """Streamed POST; returns (completion_tokens_seen, ttft, wall, engine_usage)."""
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft = None
    tokens = 0
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices", []):
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                delta = (ch.get("delta") or {})
                piece = delta.get("content") or delta.get("reasoning_content")
                if piece:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    tokens += 1
    return tokens, ttft, time.monotonic() - t0, usage, finish


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def bench_prefill(url, model, targets_ktok, temp):
    """Non-streamed max_tokens=8: usage.prompt_tokens is exact (streams carry no
    usage without stream_options); engine `timings` recorded as reference; wall
    is authoritative."""
    rows = []

    def one(chars, tag):
        prompt = filler(chars, tag) + PROMPT_TAIL
        body, wall = post(url, {"model": model, "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": 8, "temperature": temp})
        return prompt, body, wall

    prompt, body, _ = one(4096, "rie-cal")
    pt0 = (body.get("usage") or {}).get("prompt_tokens") or est_tokens(prompt)
    cpt = 4096 / max(pt0, 1)
    print(f"filler calibration: ~{cpt:.2f} chars/token", flush=True)
    for kt in targets_ktok:
        try:
            prompt, body, wall = one(int(kt * 1024 * cpt), f"rie-{kt}k")
        except urllib.error.HTTPError as e:
            rows.append({"target_ktok": kt, "skipped": e.read().decode()[:200]})
            print(f"prefill {kt}k target: skipped ({e.code})", flush=True)
            continue
        usage = body.get("usage") or {}
        pt = usage.get("prompt_tokens") or est_tokens(prompt)
        ct = usage.get("completion_tokens", 8)
        eng = body.get("timings") or {}
        rows.append({"target_ktok": kt, "prompt_tokens": pt, "wall_s": round(wall, 2),
                     "prefill_tps": round((pt - ct) / max(wall, 1e-6), 1),
                     "engine_timings": eng})
        print(f"prefill {pt:>7} tok: {rows[-1]['prefill_tps']:>7.1f} t/s wall", flush=True)
    return rows


def bench_decode(url, model, temp, tokens, reps):
    rows = []
    for i in range(reps):
        prompt = filler(2048, f"rie-dec-{i}") + PROMPT_TAIL
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": tokens, "temperature": temp, "stream": True}
        n, ttft, wall, usage, finish = post_stream(url, payload)
        ttft = ttft if ttft is not None else wall
        ct = (usage or {}).get("completion_tokens", n)
        decode_tps = ct / max(wall - ttft, 1e-6)
        rows.append({"completion_tokens": ct, "ttft_s": round(ttft, 2),
                     "decode_tps": round(decode_tps, 1), "wall_s": round(wall, 1),
                     "finish": finish})
        print(f"decode rep {i + 1}: {decode_tps:>5.1f} t/s ({ct} tok, ttft {ttft:.1f}s)", flush=True)
    return rows


def bench_concurrency(url, model, temp, streams, tokens):
    import concurrent.futures as cf
    prompt = filler(3072, f"rie-conc-{streams}") + PROMPT_TAIL
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": tokens, "temperature": temp, "stream": True}

    def one(_):
        return post_stream(url, payload)

    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=streams) as ex:
        results = list(ex.map(one, range(streams)))
    wall = time.monotonic() - t0
    total = sum((u or {}).get("completion_tokens", n) for n, _, _, u, _ in results)
    delivered = total / wall
    rows = {"streams": streams, "wall_s": round(wall, 1), "tokens": total,
            "delivered_t_per_wall_s": round(delivered, 1),
            "per_stream_ttft_s": [round(t if t is not None else w, 1)
                                  for _, t, w, _, _ in results]}
    print(f"{streams} streams: {delivered:.1f} delivered t/wall-s over {wall:.1f}s "
          f"({total} tok)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default=None, help="served model name (default: first from /v1/models)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--json", default=None)
    ap.add_argument("--salt", action="store_true",
                    help="nonce every filler tag: honest COLD prefill absolutes "
                         "(repeat runs on one pod otherwise hit the prefix cache)")
    a = ap.parse_args()
    if a.salt:
        global SALT
        SALT = "-" + uuid.uuid4().hex[:8]

    if a.model is None:
        with urllib.request.urlopen(a.url.rstrip("/") + "/v1/models", timeout=30) as r:
            a.model = json.loads(r.read())["data"][0]["id"]
    print(f"model: {a.model}  url: {a.url}  temp: {a.temperature}", flush=True)

    out = {"model": a.model, "url": a.url, "temperature": a.temperature,
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    prefill_kt = [11, 40] if a.mode == "quick" else [11, 40, 80, 100]
    dec_reps = 2 if a.mode == "quick" else 4
    conc = [1, 2] if a.mode == "quick" else [1, 2, 4]

    out["prefill"] = bench_prefill(a.url, a.model, prefill_kt, a.temperature)
    out["decode"] = bench_decode(a.url, a.model, a.temperature, 200, dec_reps)
    out["concurrency"] = [bench_concurrency(a.url, a.model, a.temperature, s, 200) for s in conc]
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
