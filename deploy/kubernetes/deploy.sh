#!/usr/bin/env bash
# Build the image and run it in a local Kubernetes cluster.
# Needs docker, kind and kubectl. Usage: bash deploy/kubernetes/deploy.sh
set -euo pipefail

readonly CLUSTER=chargehex IMAGE=chargehex:1.0.0 CONTEXT=kind-chargehex
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

docker build -t "$IMAGE" "$here/../.."
if ! kind get clusters | grep -qx "$CLUSTER"; then
  kind create cluster --config "$here/kind-config.yaml" --wait 120s
fi
kind load docker-image "$IMAGE" --name "$CLUSTER"
kubectl --context "$CONTEXT" apply -k "$here"
# The tag stays the same between builds, so restart to pick up the new image.
kubectl --context "$CONTEXT" -n chargehex rollout restart deployment/chargehex
kubectl --context "$CONTEXT" -n chargehex rollout status deployment/chargehex --timeout=180s
kubectl --context "$CONTEXT" -n chargehex get pods,svc

echo "Map: http://localhost:30096   API docs: http://localhost:30096/docs"
echo "Remove everything: kind delete cluster --name $CLUSTER"
