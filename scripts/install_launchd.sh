#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
LABEL="com.aether.server"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
PORT="${AETHER_PORT:-}"
if [ -z "$PORT" ] && [ -f "$PROJECT_DIR/.env" ]; then
  PORT="$(grep -E '^AETHER_PORT=' "$PROJECT_DIR/.env" | head -1 | cut -d= -f2- | tr -d '"')"
fi
PORT="${PORT:-8000}"

mkdir -p "$HOME/Library/LaunchAgents" "$PROJECT_DIR/.data"

cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PYTHON_BIN</string>
    <string>-m</string>
    <string>uvicorn</string>
    <string>app.main:app</string>
    <string>--host</string>
    <string>127.0.0.1</string>
    <string>--port</string>
    <string>$PORT</string>
  </array>
  <key>WorkingDirectory</key>
  <string>$PROJECT_DIR</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PYTHONPATH</key>
    <string>$PROJECT_DIR</string>
    <key>AETHER_PORT</key>
    <string>$PORT</string>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>$PROJECT_DIR/.data/aether.log</string>
  <key>StandardErrorPath</key>
  <string>$PROJECT_DIR/.data/aether.err.log</string>
</dict>
</plist>
EOF

launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"

echo "Installed $LABEL"
echo "Plist: $PLIST"
echo "Logs:  $PROJECT_DIR/.data/aether.log"
