#!/bin/sh
# Apply (or re-apply) the RIE experimental stack on Layla.
# Reads the image digest from args or the current rie-latest tag.
#
#   sh ops/rie/apply.sh                 # uses rie-latest, resolves digest
#   sh ops/rie/apply.sh sha256:...      # pins an explicit digest
set -e
resolve_digest() {
  if command -v skopeo >/dev/null 2>&1; then
    skopeo inspect --raw docker://ghcr.io/joryirving/xestrata-rie:rie-latest \
      | python3 -c 'import json,sys; print("sha256:"+json.load(sys.stdin)["_manifest"]["digest"][7:])'
  else
    # digest of the pushed manifest, as the registry reports it
    docker buildx imagetools inspect ghcr.io/joryirving/xestrata-rie:rie-latest \
      | awk '/^Digest:/{print $2}'
  fi
}
DIGEST="${1:-$(resolve_digest)}"
[ -n "$DIGEST" ] || { echo "rie: cannot resolve rie-latest digest (image not pushed yet?)"; exit 1; }
echo "pinning image digest: $DIGEST"

kubectl -n llm create configmap rie-init --from-file=init.sh=ops/rie/init.sh \
  --dry-run=client -o yaml | kubectl apply -f -

python3 - "$DIGEST" <<'EOF' > /tmp/qwen4-35b-rie-isvc.yaml
import sys, re
text = open('ops/rie/isvc.yaml').read()
text = re.sub(r'(image: ghcr\.io/joryirving/xestrata-rie)(:[^\n]+|@[^\n]+)',
              rf'\1@{sys.argv[1]}', text)
sys.stdout.write(text)
EOF
kubectl apply -f ops/rie/model.yaml
kubectl -n llm get model qwen4-35b-rie -o jsonpath='{.status.conditions[*].type}{"\n"}'
echo "Model applied; wait for PrefetchComplete before applying the ISVC."
echo "ISVC staged at /tmp/qwen4-35b-rie-isvc.yaml (digest-pinned)."
echo "PRECONDITION: scale production to 0 first (see ops/rie/model.yaml header)."
