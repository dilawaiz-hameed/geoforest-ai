#!/usr/bin/env bash
# Start one FastAPI process bound to both PORT (web UI + API) and API_PORT
# (container/loopback API), so the ML model is loaded only once in memory
# while keeping Render, OCI Caddy, and CI/CD health checks compatible.
set -euo pipefail

export PORT="${PORT:-7860}"
export API_PORT="${API_PORT:-8000}"

exec python -m api.server
