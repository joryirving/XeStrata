#!/bin/sh
# RIE init: prepare artifacts once, then serve. Sourced with an argument:
#   . /rie/init.sh prepare  |  . /rie/init.sh serve
# Model files land under /models/<cacheKey>/ (files as listed in the Model CR,
# stripped of their subdir); the engine tree is at /usr/lib/xestrata/engine.

RIE_DATA=/data/rie
RIE_PACK="$RIE_DATA/packs/qwen4-35b-a3b-UD-IQ4_XS"
RIE_MTP="$RIE_DATA/mtp/rt-qwen4-35b-a3b"
RIE_CFG=/data/rie/engine.json
ENG=/usr/lib/xestrata/engine
XES=/usr/share/xestrata

# /models holds several cache dirs with same-named shards at different revisions
# (e.g. the 81G Strata-era dir). The RIE dir is the one holding the standalone
# MTP head; resolve it once and take every path relative to it.
rie_dir() { dirname "$(dirname "$(ls /models/*/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf 2>/dev/null | head -1)")"; }
rie_shard() { D=$(rie_dir); [ -n "$D" ] && echo "$D/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000$1-of-00002.gguf"; }
mtp_gguf() { ls /models/*/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf 2>/dev/null | head -1; }

if [ "$1" = prepare ]; then
  set -e
  cd "$XES"
  export XESTRATA_GGUF_PY="$XES/third_party/main/llama.cpp/gguf-py"
  shard1=$(rie_shard 1); shard2=$(rie_shard 2)
  [ -n "$shard1" ] && [ -f "$shard1" ] || { echo "rie: RIE cache dir (with MTP head) or shard 1 not found"; exit 1; }
  [ -f "$shard2" ] || { echo "rie: shard 2 (PLE table) not found in $shard1 dir"; exit 1; }
  if [ ! -f "$RIE_PACK/experts.bin" ]; then
    echo "rie: packing experts from $shard1 (one-time)"
    python3 tools/iq_pack.py --gguf "$shard1" --out "$RIE_PACK" --compat-bf16
  fi
  if [ ! -d "$RIE_MTP" ]; then
    echo "rie: preparing MTP runtime (one-time)"
    mtp_src=$(mtp_gguf)
    [ -n "$mtp_src" ] || { echo "rie: standalone MTP gguf missing from Model files"; exit 1; }
    mkdir -p "$(dirname "$RIE_MTP")"
    python3 tools/mtp_rt.py --gguf "$mtp_src" --out "$RIE_MTP"
    # draft vocab subsets into the MTP dir, as setup.py's refresh_draft_vocab does
    cp -f "$XES/data/draft_vocab.bin" "$RIE_MTP/draft_vocab.bin"
    cp -f "$XES/data/draft_vocab_en.bin" "$RIE_MTP/draft_vocab_en.bin"
  fi
  exit 0
fi

# serve: write the engine run-config, then hand it to serve/server.py.
# Args mirror setup.py's qwen4 path (main(), the --pack/--native/--ple-gguf block):
# the PLE table for the UD-IQ4_XS pair is its shard 2; the Q8_0 Engram file is the
# llama.cpp-format table and is NOT this engine's --ple-gguf (it reads rows from the GGUF).
cat > "$RIE_CFG" <<EOF
{
  "exe": "$ENG/xestrata-engine",
  "args": [
    "--pack", "$RIE_PACK",
    "--native", "$(rie_shard 1)",
    "--ple-gguf", "$(rie_shard 2)",
    "--expert-profile", "$XES/data/expert-profile-qwen4-35b.bin",
    "--expert-cache", "auto",
    "--prefill", "auto", "--spec", "auto", "--spec-min-p", "0.5",
    "--mtp", "$RIE_MTP",
    "--draft", "mtp",
    "--kv", "int8",
    "--max-context", "102400"
  ],
  "cwd": "/data/rie/state",
  "tokenizer": "$RIE_PACK/tokenizer",
  "model_name": "qwen4-35b-a3b-rie",
  "family": "qwen4-35b-a3b",
  "parallel": 2,
  "lib_dirs": ["$ENG/lib"]
}
EOF
mkdir -p /data/rie/state
cd "$XES"
# long prefill steps on a shared-pool iGPU must not trip the stall watchdog
export XESTRATA_WATCHDOG_S="${XESTRATA_WATCHDOG_S:-300}"
export XESTRATA_UMA_HEADROOM_GIB="${XESTRATA_UMA_HEADROOM_GIB:-4}"
export XESTRATA_MEMORY_LIMIT_MIB="${XESTRATA_MEMORY_LIMIT_MIB:-50000}"
exec python3 serve/server.py --engine xestrata --config "$RIE_CFG" \
  --host 0.0.0.0 --port 8080 --no-api-key
