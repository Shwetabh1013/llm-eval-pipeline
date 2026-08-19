#!/usr/bin/env bash
set -euo pipefail

echo "Waiting for Ollama container to be healthy..."
until curl -sf http://localhost:11434/api/tags > /dev/null; do
  sleep 2
done

echo "Pulling mistral:7b-instruct-q4_K_M into the container (this downloads ~4.4GB)..."
docker exec mistral-ollama ollama pull mistral:7b-instruct-q4_K_M

echo "Done. Verify with: docker exec mistral-ollama ollama list"
