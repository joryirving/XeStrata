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
  # One-shot: drop the engine's LEARNED expert-ranking (written by
  # --expert-profile-save into cwd). Random-filler bench/needle traffic
  # poisons the ranking (learned 2026-12-12: a polluted file halved
  # prompt-path prefill on every later pod, hit-rate metrics stayed high).
  # With RIE_RESET_PROFILE=1 the next pod starts from the shipped profile.
  if [ "${RIE_RESET_PROFILE:-0}" = 1 ]; then
    rm -f /data/rie/state/expert-profile-*.bin && echo "rie: learned expert profile reset"
  fi
  export XESTRATA_GGUF_PY="$XES/third_party/main/llama.cpp/gguf-py"
  shard1=$(rie_shard 1); shard2=$(rie_shard 2)
  [ -n "$shard1" ] && [ -f "$shard1" ] || { echo "rie: RIE cache dir (with MTP head) or shard 1 not found"; exit 1; }
  [ -f "$shard2" ] || { echo "rie: shard 2 (PLE table) not found in $shard1 dir"; exit 1; }
  if [ ! -f "$RIE_PACK/native_experts.txt" ]; then
    echo "rie: packing experts from $shard1 (one-time)"
    python3 tools/iq_pack.py --gguf "$shard1" --out "$RIE_PACK" --compat-bf16
  fi
  # runtime compression libs the image lacks (engine was built against the runner's
  # libblosc2; Fedora's dnf cannot install into this image at runtime). Extract the
  # pinned fc45 shared objects next to the data; idempotent, offline after first run.
  if [ ! -e "$RIE_DATA/native-libs/libblosc2.so.7" ]; then
    mkdir -p "$RIE_DATA/native-libs"
    # hwloc-libs: the Level Zero UR adapter needs libhwloc.so.15 (the runner had it;
    # the fc45 base image does not) or the SYCL runtime sees no GPU at all.
    for pkg in blosc2 zlib-ng hwloc-libs; do
      # ask the image's own repo config for the right rpm URL (mirrors move; the
      # debug pass showed repoquery resolves cleanly inside this pod network)
      url=$(dnf repoquery --location "$pkg.x86_64" 2>/dev/null | grep x86_64 | head -1)
      [ -n "$url" ] || case $pkg in
        blosc2) url=https://dl.fedoraproject.org/pub/fedora/linux/releases/45/Everything/x86_64/os/Packages/b/blosc2-2.22.0-3.fc45.x86_64.rpm;;
        zlib-ng) url=https://dl.fedoraproject.org/pub/fedora/linux/releases/45/Everything/x86_64/os/Packages/z/zlib-ng-2.3.3-6.fc45.x86_64.rpm;;
        hwloc-libs) url=https://dl.fedoraproject.org/pub/fedora/linux/updates/45/Everything/x86_64/Packages/h/hwloc-libs-2.16.0-1.fc45.x86_64.rpm;;
      esac
      curl -fsS --retry 3 --connect-timeout 20 -o /tmp/$pkg.rpm "$url" \
        || { echo "rie: fetch $pkg failed ($url)"; exit 1; }
      rpm2cpio /tmp/$pkg.rpm | python3 /rie/cpio_extract.py "$RIE_DATA/native-libs" >/dev/null
    done
    # the engine's SONAME is libblosc2.so.7 (runner build); fc45 ships .so.6
    ln -sf libblosc2.so.2.22.0 "$RIE_DATA/native-libs/libblosc2.so.7"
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
# Sweep levers (E2 arms) are env-overridable so each arm is an ISVC patch, not a
# ConfigMap rewrite. Defaults = Arm B best-known (2026-12-12): expert-cache auto
# consumes ALL free VRAM on this UMA board, leaving no headroom for the segmented
# verify-window graphs -> thousands of evict/recapture events per minute and
# degrading decode; 6144 slots keeps ~7 GiB free and BEATS the llama.cpp baseline
# on every arm (prefill 1552/1589, decode ~29, 2-stream 24.3, 0 evictions).
RIE_EXPERT_CACHE="${RIE_EXPERT_CACHE:-6144}"
# CPU prefill share (drift saga RESOLVED 2026-12-13 22:0xZ): the engine's
# default arms the CPU share only if the host has 0.27 GiB + 3 GiB free AFTER
# the arena maps -- structurally impossible once the expert arena is registered
# (UMA: the arena IS host RAM; evening boots showed "0.0 GiB free"), so the
# share silently disarms and prefill drops ~45%. Same-window A/B (cache 4096,
# salted, reused=0): OFF 706 tok/s vs ON 1164/1289 @11K (+65-83%), decode
# unaffected (33.3). Forcing via the explicit env (engine warns and keeps).
# "0" here restores the engine default. See STATE.md H6.
RIE_PREFILL_CPU_SHARE="${RIE_PREFILL_CPU_SHARE:-auto}"
export XESTRATA_PREFILL_CPU_SHARE="$RIE_PREFILL_CPU_SHARE"
RIE_PREFILL="${RIE_PREFILL:-auto}"
RIE_KV="${RIE_KV:-int8}"
# Slot count: ONE is the promoted default (operator 2026-12-13: prefer a
# single slot unless concurrency proves its keep).  Measured 04:20Z under
# governor/EPP=performance: 1 slot x 262144 keeps the FULL 6144-slot expert
# cache, leaves 14518 MiB VRAM free, prefill 1510/1744 @11K/40K, decode
# 38.9/39.1, 2-stream delivered 32.0 -- matching the 2-slot x 102400
# canonical on prefill/decode at 2.5x the per-slot context and +2 GiB free
# VRAM.  The 2-slot win is only ~15% on true 2-stream aggregate, which the
# batch-MTP + path-(b) work targets on a single slot instead.
RIE_SLOTS="${RIE_SLOTS:-1}"
# Per-slot context window: 262144 is the promoted single-slot default.  int8
# KV ~2.84 GiB resident host copy at full depth (kv-resident auto, 32768
# cells/layer); a single slot leaves ample VRAM, so the expert cache no
# longer auto-shrinks (the 6144->5269 shrink was a two-slot pressure effect).
RIE_MAXCTX="${RIE_MAXCTX:-262144}"
RIE_KV_RESIDENT="${RIE_KV_RESIDENT:-}"  # empty: engine default; "auto" = host-RAM KV streaming
RES_ARG=""; [ -n "$RIE_KV_RESIDENT" ] && RES_ARG=",
    \"--kv-resident\", \"$RIE_KV_RESIDENT\""
RIE_VRAM_RESERVE_MIB="${RIE_VRAM_RESERVE_MIB:-}"  # empty: engine default (a 32nd of memory)
VRAM_ARG=""; [ -n "$RIE_VRAM_RESERVE_MIB" ] && VRAM_ARG=",
    \"--vram-reserve-mib\", \"$RIE_VRAM_RESERVE_MIB\""
# Prefill borrow lever (TTFT investigation 2026-12-13): the batched prompt path
# borrows expert-cache slots for its staging buffers and refills them after
# (~180 ms on every batched read, short or long). "1" adds --no-prefill-borrow
# (prefill keeps its own buffers; costs VRAM we have to spare, may change
# long-prompt throughput) so the refill cost can be A/B'd live. Empty = borrow.
RIE_NO_PREFILL_BORROW="${RIE_NO_PREFILL_BORROW:-}"
BORROW_ARG=""; [ -n "$RIE_NO_PREFILL_BORROW" ] && BORROW_ARG=", \"--no-prefill-borrow\""
# RIE_ENGINE_EXTRA=", \"--flag\", \"val\"" (diagnostic arms only): extra engine args, empty in the canonical config
EXTRA_ARG=""; [ -n "$RIE_ENGINE_EXTRA" ] && EXTRA_ARG="$RIE_ENGINE_EXTRA"
# Drafter lever for the off/mtp/dflash2 comparison (operator 2026-12-13).
# Default "mtp" reproduces every number measured to date.  The engine's own
# fallback (generate.cpp: --draft dflash2 that cannot load degrades to mtp,
# --draft-fallback mtp loads the MTP beside a DFlash2 pack) is what makes the
# experimental arm safe to run.  "--mtp" stays in every arm: the engine
# clears it itself for --draft off, so memory accounting stays uniform.
RIE_DRAFT="${RIE_DRAFT:-mtp}"
RIE_DFLASH_PACK="${RIE_DFLASH_PACK:-}"
RIE_DRAFT_TAP="${RIE_DRAFT_TAP:-}"  # e.g. block-input; only images carrying the Qwen4 DFlash2 port take it
# With RIE_DRAFT=dflash2, "none" FORCES the block drafter (the MTP is not
# loaded, so the start's drafter probe cannot hand the job back to it --
# measured 2026-12-13: on its synthetic probe text the MTP beat DFlash2
# 40.9 vs 33.3 t/s and the engine released the pack).  "mtp" is the safe
# production default: the probe keeps the faster one.
RIE_DRAFT_FALLBACK="${RIE_DRAFT_FALLBACK:-mtp}"
case "$RIE_DRAFT" in
  off)     DRAFT_LINE="\"--draft\", \"off\"" ;;
  mtp)     DRAFT_LINE="\"--draft\", \"mtp\"" ;;
  auto)    # both drafters loaded (XESTRATA_DRAFT_PROBE=0: no arm is released
           # at the start); each request picks via its sampling key
           # "xestrata_draft": mtp|dflash2 -- the drift-proof A/B lane
    [ -n "$RIE_DFLASH_PACK" ] || { echo "rie: RIE_DRAFT=auto needs RIE_DFLASH_PACK"; exit 1; }
    export XESTRATA_DRAFT_PROBE="${XESTRATA_DRAFT_PROBE:-0}"
    TAP_ARG=""; [ -n "$RIE_DRAFT_TAP" ] && TAP_ARG=", \"--draft-tap\", \"$RIE_DRAFT_TAP\""
    DRAFT_LINE="\"--draft\", \"auto\", \"--draft-model\", \"$RIE_DFLASH_PACK\", \"--draft-fallback\", \"mtp\"${TAP_ARG}" ;;
  dflash2)
    [ -n "$RIE_DFLASH_PACK" ] || { echo "rie: RIE_DRAFT=dflash2 needs RIE_DFLASH_PACK"; exit 1; }
    TAP_ARG=""; [ -n "$RIE_DRAFT_TAP" ] && TAP_ARG=", \"--draft-tap\", \"$RIE_DRAFT_TAP\""
    DRAFT_LINE="\"--draft\", \"dflash2\", \"--draft-model\", \"$RIE_DFLASH_PACK\", \"--draft-fallback\", \"$RIE_DRAFT_FALLBACK\"${TAP_ARG}" ;;
  *)       echo "rie: RIE_DRAFT must be off|mtp|auto|dflash2"; exit 1 ;;
esac
cat > "$RIE_CFG" <<EOF
{
  "exe": "$ENG/xestrata-engine",
  "args": [
    "--pack", "$RIE_PACK",
    "--native", "$(rie_shard 1)",
    "--ple-gguf", "$(rie_shard 2)",
    "--expert-profile", "$XES/data/expert-profile-qwen4-35b.bin",
    "--expert-cache", "$RIE_EXPERT_CACHE",
    "--prefill", "$RIE_PREFILL", "--spec", "auto", "--spec-min-p", "0.5",
    "--mtp", "$RIE_MTP",
    ${DRAFT_LINE},
    "--kv", "$RIE_KV",
    "--max-context", "$RIE_MAXCTX"${RES_ARG}${VRAM_ARG}${BORROW_ARG}${EXTRA_ARG}
  ],
  "cwd": "/data/rie/state",
  "log": "$RIE_DATA/engine.log",
  "tokenizer": "$RIE_PACK/tokenizer",
  "model_name": "qwen4-35b-a3b-rie",
  "family": "qwen4-35b-a3b",
  "parallel": $RIE_SLOTS,
  "lib_dirs": ["$ENG/lib", "$RIE_DATA/native-libs"]
}
EOF
mkdir -p /data/rie/state
cd "$XES"
# long prefill steps on a shared-pool iGPU must not trip the stall watchdog
export XESTRATA_WATCHDOG_S="${XESTRATA_WATCHDOG_S:-300}"
# cold first load (experts -> iGPU, PLE table, from disk) can pass the 900 s default
export XESTRATA_ENGINE_READY_S="${XESTRATA_ENGINE_READY_S:-3600}"
export XESTRATA_UMA_HEADROOM_GIB="${XESTRATA_UMA_HEADROOM_GIB:-4}"
export XESTRATA_MEMORY_LIMIT_MIB="${XESTRATA_MEMORY_LIMIT_MIB:-50000}"
# no API key + cluster-internal only: accept any Host (probes arrive as the svc DNS name)
export XESTRATA_ALLOWED_HOSTS="${XESTRATA_ALLOWED_HOSTS:-*}"
exec python3 serve/server.py --engine xestrata --config "$RIE_CFG" \
  --host 0.0.0.0 --port 8080 --no-api-key
