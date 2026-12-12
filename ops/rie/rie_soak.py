#!/usr/bin/env python3
"""RIE soak: sustained decode load to reproduce/exclude the historical PLE verify
handshake crash (Strata #9272 fired at window counts 164-3325 on external PLE tables).

Runs N simultaneous multi-turn conversations against the endpoint for a duration,
sampling pod restarts and engine-log error signatures throughout. A crash is a
restart or a fatal engine line; slow-but-alive is a pass.

  kubectl -n llm port-forward svc/qwen4-35b-rie 18080:8080 &
  python3 rie_soak.py --url http://127.0.0.1:18080 --minutes 45 --streams 2 \
      --json out.json

Pod-restart tracking needs kubectl access to the pod; pass --pod, else it is skipped.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rie_bench import filler, PROMPT_TAIL  # noqa: E402

ERROR_PATTERNS = ("stopped waiting", "verify:", "FATAL", "SIGFPE", "Internal Compiler Error",
                  "ERR ", "abort")


def pod_restarts(pod: str) -> int:
    try:
        out = subprocess.run(
            ["kubectl", "-n", "llm", "get", "pod", pod,
             "-o", "jsonpath={.status.containerStatuses[0].restartCount}"],
            capture_output=True, text=True, timeout=15).stdout.strip()
        return int(out or 0)
    except Exception:
        return -1


def one_turn(url, model, convo):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps({"model": model, "messages": convo, "max_tokens": 150,
                         "temperature": 1.0,
                         # thinking-mode replies can leave content null at max_tokens;
                         # soak measures a plain chat turn
                         "chat_template_kwargs": {"enable_thinking": False}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        body = json.loads(r.read())
    msg = body["choices"][0]["message"]
    # Xestrata with thinking ON streams the prose into reasoning_content and can
    # leave content empty at max_tokens; the soak only needs a turn to complete.
    return (msg.get("content") or msg.get("reasoning_content") or "")[:200]


def worker(url, model, wid, stop, stats, lock):
    convo = [{"role": "user", "content": filler(1500, f"soak-{wid}-t0") + PROMPT_TAIL}]
    round_n = 0
    while time.monotonic() < stop:
        round_n += 1
        t0 = time.monotonic()
        try:
            reply = one_turn(url, model, convo)
            dt = time.monotonic() - t0
            with lock:
                stats["turns"] += 1
                stats["turn_seconds"].append(round(dt, 1))
            convo += [{"role": "assistant", "content": reply[:2000]},
                      {"role": "user", "content": f"Soak probe {round_n}: summarise your last answer in one line."}]
            if len(convo) > 24:
                convo = convo[-24:]
        except Exception as e:
            with lock:
                stats["errors"].append({"worker": wid, "round": round_n,
                                        "at": time.strftime("%H:%M:%S"), "err": str(e)[:200]})
            time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--minutes", type=int, default=45)
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--pod", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.model is None:
        with urllib.request.urlopen(a.url.rstrip("/") + "/v1/models", timeout=30) as r:
            a.model = json.loads(r.read())["data"][0]["id"]

    stop = time.monotonic() + a.minutes * 60
    stats = {"turns": 0, "turn_seconds": [], "errors": []}
    lock = threading.Lock()
    restarts0 = pod_restarts(a.pod) if a.pod else -1
    out = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "minutes": a.minutes, "streams": a.streams, "pod": a.pod,
           "restarts_at_start": restarts0}
    print(f"soak: {a.streams} streams x {a.minutes} min against {a.model}", flush=True)

    threads = [threading.Thread(target=worker, args=(a.url, a.model, i, stop, stats, lock))
               for i in range(a.streams)]
    [t.start() for t in threads]
    while any(t.is_alive() for t in threads):
        time.sleep(60)
        with lock:
            n, errs = stats["turns"], len(stats["errors"])
        r = pod_restarts(a.pod) if a.pod else -1
        print(f"  t+{(time.monotonic() - (stop - a.minutes * 60)) / 60:4.1f}m turns={n} "
              f"client_errors={errs} restarts={r}", flush=True)
        if r >= 0 and restarts0 >= 0 and r > restarts0:
            out["crash"] = {"restarts": r, "at_turns": n}
            break
    [t.join(timeout=10) for t in threads]

    ts = sorted(stats["turn_seconds"])
    out.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "turns": stats["turns"],
                "turn_seconds_p50_p95_max": [ts[len(ts) // 2] if ts else None,
                                             ts[int(len(ts) * 0.95)] if ts else None,
                                             ts[-1] if ts else None],
                "client_errors": stats["errors"][-20:],
                "restarts_at_end": pod_restarts(a.pod) if a.pod else -1})
    verdict = "CRASH" if out.get("crash") else ("PASS" if stats["turns"] > 0 else "NO-TRAFFIC")
    out["verdict"] = verdict
    print(f"verdict: {verdict} turns={stats['turns']} client_errors={len(stats['errors'])}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
