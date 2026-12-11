#!/bin/sh
# Close an experiment window: restore production, resume Flux, force a sync, verify.
# Safe to re-run. Aborts loudly if any step cannot be verified.
set -e
kubectl -n llm scale inferenceservice qwen4-35b-layla --replicas=1
kubectl -n llm patch kustomization litellm --type=merge -p '{"spec":{"suspend":false}}'
[ "$(kubectl -n llm get kustomization litellm -o jsonpath='{.spec.suspend}')" != "true" ] || {
  echo "resume failed"; exit 1; }
kubectl -n llm annotate kustomization litellm reconcile.fluxcd.io/requestedAt="$(date -u +%FT%TZ)" --overwrite
echo "prod scaling up (model load ~6-10 min); Flux resync requested."
echo "verify: kubectl -n llm get inferenceservice qwen4-35b-layla kustomization litellm"
echo "then:   direct /health on the pod + a tiny generation from the slow group."
