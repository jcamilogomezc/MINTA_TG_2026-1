#!/usr/bin/env sh
set -eu

# Load local environment variables if available (.env is gitignored)
if [ -f ".env" ]; then
  # shellcheck disable=SC1091
  . ./.env
fi

PORT="${1:-${NGROK_PORT:-3000}}"
TOKEN="${NGROK_AUTHTOKEN:-}"

if ! command -v ngrok >/dev/null 2>&1; then
  echo "Error: ngrok CLI is not installed or not in PATH."
  echo "Install from https://ngrok.com/download"
  exit 1
fi

if [ -z "$TOKEN" ]; then
  echo "Error: NGROK_AUTHTOKEN is not set."
  echo "Create a .env file from .env.example and set your token."
  exit 1
fi

echo "Configuring ngrok auth token..."
ngrok config add-authtoken "$TOKEN" >/dev/null

echo "Starting ngrok tunnel for http://localhost:$PORT ..."
ngrok http "$PORT" --log=stdout > .ngrok.log 2>&1 &
NGROK_PID=$!

cleanup() {
  if kill -0 "$NGROK_PID" >/dev/null 2>&1; then
    kill "$NGROK_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

URL=""
ATTEMPTS=0
MAX_ATTEMPTS=40

while [ -z "$URL" ] && [ "$ATTEMPTS" -lt "$MAX_ATTEMPTS" ]; do
  ATTEMPTS=$((ATTEMPTS + 1))
  URL="$(python -c "import json,urllib.request
try:
    data=json.load(urllib.request.urlopen('http://127.0.0.1:4040/api/tunnels', timeout=1))
    print(next((t.get('public_url','') for t in data.get('tunnels',[]) if str(t.get('public_url','')).startswith('https://')), ''))
except Exception:
    print('')" 2>/dev/null || true)"
  [ -n "$URL" ] && break
  sleep 1
done

if [ -z "$URL" ]; then
  echo "Could not detect ngrok HTTPS URL automatically."
  echo "Check ngrok output in .ngrok.log or visit http://127.0.0.1:4040"
else
  echo ""
  echo "Tunnel ready:"
  echo "$URL"
  echo ""
  echo "Open this HTTPS URL on your phone."
fi

echo "Press Ctrl+C to stop the tunnel."
wait "$NGROK_PID"
