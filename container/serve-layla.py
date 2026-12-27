# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prepare the staged Layla GGUFs and start the XeStrata server."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ENGINE = Path("/usr/lib/xestrata/engine")
SHARE = Path("/usr/share/xestrata")


def prepare(model: Path, ple: Path, mtp: Path, work: Path) -> tuple[Path, Path]:
    for path in (model, ple, mtp):
        if not path.is_file():
            raise SystemExit(f"Staged model file is missing: {path}")
    pack, draft = work / "pack", work / "mtp"
    if not (pack / "native_experts.txt").is_file():
        subprocess.run([sys.executable, str(SHARE / "tools/iq_pack.py"),
                        "--gguf", str(model), "--out", str(pack), "--compat-bf16"], check=True)
    if not draft.is_dir():
        # Publish the draft only after conversion and vocab copies succeed.
        pending = work / "mtp.pending"
        subprocess.run([sys.executable, str(SHARE / "tools/mtp_rt.py"),
                        "--gguf", str(mtp), "--out", str(pending)], check=True)
        for name in ("draft_vocab.bin", "draft_vocab_en.bin"):
            shutil.copyfile(SHARE / "data" / name, pending / name)
        pending.rename(draft)
    return pack, draft


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ple", type=Path, required=True)
    parser.add_argument("--mtp", type=Path, required=True)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--expert-cache", type=int, default=6144)
    args = parser.parse_args()

    work = Path("/work")
    work.mkdir(parents=True, exist_ok=True)
    # The learned expert profile survives the pod when /root/.cache is a persistent volume
    # (home-ops keeps that choice); serve only loads it back when the model shape matches.
    profile_dir = Path("/root/.cache/xestrata")
    profile_dir.mkdir(parents=True, exist_ok=True)
    pack, draft = prepare(args.model.absolute(), args.ple.absolute(), args.mtp.absolute(), work)
    config = work / "engine.json"
    config.write_text(json.dumps({
        "exe": str(ENGINE / "xestrata-engine"),
        "args": [
            "--pack", str(pack), "--native", str(args.model.absolute()), "--ple-gguf", str(args.ple.absolute()),
            "--expert-profile", str(SHARE / "data/expert-profile-qwen4-35b.bin"),
            "--expert-cache", str(args.expert_cache), "--prefill", "auto", "--spec", "auto", "--spec-min-p", "0.5",
            "--mtp", str(draft), "--draft", "mtp", "--kv", "int8", "--max-context", str(args.context),
            # XESTRATA_SERVE_ARGS: engine flags a deployment tunes without another image (shlex-split, appended, so
            # one repeated here wins over the defaults above)
        ] + shlex.split(os.environ.get("XESTRATA_SERVE_ARGS", "")),
        "expert_profile_save": str(profile_dir / "expert-profile-qwen4-35b-layla.bin"),
        "cwd": str(work),
        "log": str(work / "engine.log"),
        "tokenizer": str(pack / "tokenizer"),
        "model_name": "qwen4-35b-layla",
        "family": "qwen4-35b-a3b",
        "parallel": 1,
        "lib_dirs": [str(ENGINE / "lib")],
    }), encoding="utf-8")
    os.execv(sys.executable, [sys.executable, str(SHARE / "serve/server.py"), "--engine", "xestrata",
                              "--config", str(config), "--host", "0.0.0.0", "--port", "8080", "--no-api-key"])


if __name__ == "__main__":
    main()
