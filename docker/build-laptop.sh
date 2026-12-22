#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec docker buildx bake -f docker/compose.yaml --set '*.context=.' --load --progress=auto laptop
