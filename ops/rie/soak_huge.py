#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""RIE whale soak: the ~220K-context stability arm per SOAK-220K-DESIGN.md.

One conversation is filled with salted filler to ~220,000 tokens (a cold read
of that is the ~125-165 s prefill the fidelity run measured), then every
A_EVERY_S seconds a short user turn is appended and answered with 32 tokens.
Every cycle after the first must ride the prefix-reuse path; reuse collapse,
parking growth, or elastic-KV streaming pathology show up here as wall-time
or error trends long before a needle test would notice.

    kubectl -n llm port-forward svc/qwen4-35b-rie 18080:8080 &
    nohup python3 ops/rie/soak_huge.py --hours 8 \
        --json results/.../soak-220k.jsonl &

Abort conditions (the design's): pod restart > 0, a client error that survives
one retry, or an A-turn wall beyond 3x the first-hour median. The engine log is
cumulative on the PVC across pods, so ERR / gpu_wait_timeout counts are deltas
against the boot-time baseline recorded at start.
"""
import argparse
import json
import random
import statistics
import subprocess
import sys
import time
import urllib.request

WHALE_TARGET = 220_000          # prompt tokens (measured, not estimated: turn 2 corrects turn 1)
HEADROOM_MIN = 30_000           # never approach 262144 closer than this
MAX_CONTEXT = 262_144
A_EVERY_S = 300
TOKENS_PER_WORD = 1.89          # measured 2026-12-14: 33600 filler words -> 63454 prompt tokens
REPLY_TOKENS = 32
FILLER_WORDS = ("alpha basalt cedar dune echo fjord gneiss hollow inlier jetty karst loam moraine "
                "nexus oolite pike quarry rill sherd talus umbra vellum wadi xenolith yole zephyr").split()
A_TAIL = "\n\nSummarise your last answer in one line."
PF_CMD = ["kubectl", "-n", "llm", "port-forward", "svc/qwen4-35b-rie", "18080:8080"]


def restart_count(pod: str) -> int:
    try:
        out = subprocess.run(["kubectl", "-n", "llm", "get", "pod", pod,
                              "-o", "jsonpath={.status.containerStatuses[0].restartCount}"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out) if out.isdigit() else 0
    except Exception:
        return 0


def engine_counts(pod: str):
    try:
        out = subprocess.run(["kubectl", "-n", "llm", "exec", pod, "--", "sh", "-c",
                              "grep -c '^ERR ' /data/rie/engine.log; "
                              "grep -c 'gpu_wait_timeout' /data/rie/engine.log; "
                              "grep VmRSS /proc/$(ps -o pid= -C xestrata-engine | head -1 | tr -d ' ')/status 2>/dev/null | awk '{print $2}'; "
                              "df -m /data/rie | awk 'NR==2{print $4}'"],
                             capture_output=True, text=True, timeout=60).stdout.split()
        while len(out) < 4:
            out.append("")
        return out[:4]
    except Exception:
        return ["", "", "", ""]


def ensure_pf(url: str):
    try:
        with urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/v1/models", timeout=5):
            return
    except Exception:
        pass
    subprocess.run(["pkill", "-f", "port-forward.*qwen4-35b-rie"], capture_output=True)
    time.sleep(1)
    with open("/tmp/pf-soak.log", "ab") as lf:
        subprocess.Popen(PF_CMD, stdout=lf, stderr=lf)
    for _ in range(10):
        time.sleep(3)
        try:
            with urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/v1/models", timeout=5):
                return
        except Exception:
            pass
    raise RuntimeError("port-forward could not be restored")


def chat(url: str, model: str, messages, timeout=1800):
    body = {"model": model, "messages": messages, "max_tokens": REPLY_TOKENS, "temperature": 0}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    wall = time.monotonic() - t0
    u = d["usage"]
    content = d["choices"][0]["message"]["content"]
    return wall, u.get("prompt_tokens", 0), u.get("prompt_tokens_details", {}).get("cached_tokens", 0), content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b-rie")
    ap.add_argument("--pod", required=True)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()

    rng = random.Random()
    start = time.time()
    base = engine_counts(a.pod)
    out = open(a.json, "a", buffering=1)
    out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ev": "start",
                          "pod": a.pod, "hours": a.hours, "err_base": base[0], "gwt_base": base[1]}) + "\n")

    words = int(WHALE_TARGET / TOKENS_PER_WORD)
    filler = " ".join(rng.choice(FILLER_WORDS) for _ in range(words))
    msgs = [{"role": "user", "content": filler + "\n\nAcknowledge this context in one word."}]
    last_text = ""     # the engine's own last reply, carried verbatim into the next request: closer to
    # real serving semantics than a fabricated assistant line (the design's park/resume fidelity)
    first_med = []
    last_telemetry = 0.0
    turn = 0
    aborted = None

    while time.time() - start < a.hours * 3600 and aborted is None:
        cycle_t0 = time.time()
        turn += 1
        content = ""
        try:
            ensure_pf(a.url)
            wall, pt, cached, content = chat(a.url, a.model, msgs)
            err = None
        except Exception as e:
            err = str(e)[:120]
            wall, pt, cached = 0.0, 0, 0
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ev": "turn", "turn": turn,
               "wall_s": round(wall, 1), "pt": pt, "cached": cached, "err": err}
        # turn-1 correction: aim the filler at the token target from the measured ratio
        if turn == 1 and pt and abs(pt - WHALE_TARGET) / WHALE_TARGET > 0.03:
            scale = WHALE_TARGET / pt
            words = max(1000, int(words * scale))
            filler = " ".join(rng.choice(FILLER_WORDS) for _ in range(words))
            msgs = [{"role": "user", "content": filler + "\n\nAcknowledge this context in one word."}]
            rec["recalibrated_words"] = words
        if pt and pt + REPLY_TOKENS > MAX_CONTEXT - HEADROOM_MIN:
            aborted = f"prompt {pt} eats the headroom"
        if err:
            try:
                wall, pt, cached, content = chat(a.url, a.model, msgs)
                rec["retry_ok"] = True
                rec["wall_s"], rec["pt"], rec["cached"] = round(wall, 1), pt, cached
                err = None
            except Exception as e2:
                aborted = f"retry failed: {str(e2)[:120]}"
        if not aborted and wall and turn > 1:
            first_med.append(wall)
            if len(first_med) > 12 and wall > 3.0 * statistics.median(first_med[:-1]):
                aborted = f"wall {wall:.0f}s > 3x median {statistics.median(first_med[:-1]):.0f}s"
        # commit the real conversation only after the answer is banked
        if not aborted:
            msgs.append({"role": "user", "content": "Summarise your last answer in one line."})
            msgs.append({"role": "assistant", "content": content or "Noted."})
            if len(msgs) > 40:      # the whale prefix dominates; trimming tails keeps prompts ~220K
                msgs = [msgs[0]] + msgs[-8:]
        out.write(json.dumps(rec) + "\n")

        rc = restart_count(a.pod)
        if rc > 0:
            aborted = f"pod restarts={rc}"
        if time.time() - last_telemetry > 600:
            c = engine_counts(a.pod)
            out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ev": "telemetry",
                                  "turn": turn, "restarts": rc, "err_delta": int(c[0] or 0) - int(base[0] or 0),
                                  "gwt_delta": int(c[1] or 0) - int(base[1] or 0),
                                  "rss_kb": c[2], "data_free_mb": c[3]}) + "\n")
            if int(c[0] or 0) - int(base[0] or 0) > 0 or int(c[1] or 0) - int(base[1] or 0) > 0:
                aborted = f"engine ERR/gwt delta {c[0]}/{c[1]} vs base {base[0]}/{base[1]}"
            last_telemetry = time.time()
        sleep = A_EVERY_S - (time.time() - cycle_t0)
        if sleep > 0:
            time.sleep(sleep)

    out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ev": "end",
                          "turns": turn, "aborted": aborted}) + "\n")
    sys.exit(1 if aborted else 0)


if __name__ == "__main__":
    main()
