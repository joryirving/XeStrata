<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# RIE — Recursive Inference Engineering (research program)

This fork is the workspace of the RIE program: maximize Qwen4-35B-A3B inference on
Layla (Intel Arc B390 iGPU, Panther Lake, 64 GB UMA, Talos Linux). Research work,
not product branching. These rules survive context compaction; the live program
state (objectives, hypotheses, results, workloads) lives outside git at
`~/git/repo-bench/rie/STATE.md` — read it before resuming anything.

## Working rules
- Experimental commits go on branch `rie` (and `rie/*` topics) in this fork; `main`
  stays a clean mirror of `MistVVK/XeStrata` upstream.
- Engine-level changes are authorized: kernels, memory, scheduling, batching,
  speculative decoding, build flags. Keep them minimal, isolated, and measurable;
  each experiment commit states the hypothesis and measurement in its message body.
- Never break the `free` build mode. Intel SYCL is the target lane; keep AMD/NVIDIA
  paths compiling.
- Build remotely (GitHub Actions, `.github/workflows/rie-image.yml`); images push to
  `ghcr.io/joryirving/xestrata-rie`, tags `rie-<short-sha>`. Do not build engines or
  images on the laptop.
- Benchmarks run only on Layla through the experimental ISVC endpoint, never through
  LiteLLM or the production `qwen4-35b-slow` route.
- Evidence (configs, raw outputs, verdicts) goes to `~/git/repo-bench/results/` and a
  summary into `rie/STATE.md` — never into code comments or this file.
- Retain the immutable best-known engine by image digest; record the digest in STATE.md.

## Fidelity floor
UD-IQ4_XS backbone or better with Q8_0 Engram. No silent quant downgrades to buy
throughput. Quality probes (recall needles, tool-calling smoke) gate any promotion.

## Safety
- Production on Layla is `llm/qwen4-35b-layla` (llama.cpp, Flux-managed) and is not
  modified by this program. Experimental workloads are labeled `app.kubernetes.io/managed-by: rie`
  and deleted when done; keep the ledger in STATE.md honest.
- No home-ops commits; one-time infra needs go in a consolidated operator proposal.
