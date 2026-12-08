#!/usr/bin/env bash
# Start the web app.
#   ./run_webapp.sh                 -> only this computer:   http://127.0.0.1:8000
#   HOST=0.0.0.0 ./run_webapp.sh    -> anyone on the same Wi-Fi/network can open http://<this computer's IP>:8000
#   PORT=8001 ./run_webapp.sh       -> use another port
set -euo pipefail
cd "$(dirname "$0")"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

if [ ! -x .venv/bin/python ]; then
  echo "Creating Python environment in .venv ..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r webapp/requirements.txt
  else
    python3 -m venv .venv
    .venv/bin/pip install -r webapp/requirements.txt
  fi
fi

if [ -f webapp/artifacts/meta.json ]; then
  echo "Using the real model in webapp/artifacts/"
else
  echo "webapp/artifacts/ is empty: starting in DEMO mode (synthetic data)."
  echo "Unzip webapp_artifacts.zip from the notebook into webapp/artifacts/ for the real model."
fi

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is already in use (an earlier copy of the app?)."
  echo "Stop it with:  pkill -f 'uvicorn server:app'   or start on another port:  PORT=8001 ./run_webapp.sh"
  exit 1
fi

echo "Open: http://127.0.0.1:$PORT"
if [ "$HOST" = "0.0.0.0" ]; then
  IP=$(ipconfig getifaddr en0 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || true)
  [ -n "${IP:-}" ] && echo "Others on your network: http://$IP:$PORT"
fi
cd webapp
exec ../.venv/bin/uvicorn server:app --host "$HOST" --port "$PORT"
