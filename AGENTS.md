<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Notes for coding agents

- Read `LOCAL.md` (gitignored) before running builds, tests, containers, or measuring locks; store logs in `<data>/records/`.
- Run `tools/lint/run.sh` before committing, test affected targets (`free`, `contrib-llvm`, touched Windows `.obj`, or Python/launcher tests), and mark unrun checks `unverified`.
- Share one runtime-capability-dispatched compute stack across both text engines and image models with smaller-device fallbacks, keeping `free` working without non-free libraries.
- Keep `setup.py` and all CLI/GUI entries in parity; keep weight-creation scripts in `MistVVK/llm-weight-tools` and fetch pinned SHA-256 model artifacts from Hugging Face.
- RIE research program: read `RIE.md` (fork rules) and `~/git/repo-bench/rie/STATE.md` (live state) before touching the `rie` branches or the RIE CI/image pipeline. Operating mode is CONTINUOUS ENGINEERING (operator 2026-12-13): never idle-wait on hardware windows, CI, or wakes; when hardware is busy, work the source backlog in STATE.md. Identifying a bottleneck does not close a lane — attempt the fix.
