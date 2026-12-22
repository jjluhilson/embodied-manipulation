#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec docker compose -f compose.yaml up -d --no-build --pull never laptop
