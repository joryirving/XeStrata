#!/bin/sh
# Open an experiment window on Layla: suspend Flux's litellm kustomization so it
# cannot restore production replicas, then scale qwen4-35b-layla to 0.
# LiteLLM one-way fallback routes qwen4-35b-slow to Ganyu while closed.
# Pair with window-close.sh; procedure owner: ~/git/repo-bench/rie/STATE.md.
set -e
kubectl -n llm patch kustomization litellm --type=merge -p '{"spec":{"suspend":true}}'
[ "$(kubectl -n llm get kustomization litellm -o jsonpath='{.spec.suspend}')" = "true" ] || {
  echo "suspend failed"; exit 1; }
kubectl -n llm scale inferenceservice qwen4-35b-layla --replicas=0
echo "window OPEN $(date -u +%FT%TZ): flux suspended, prod scaled 0"
