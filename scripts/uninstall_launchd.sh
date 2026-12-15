#!/usr/bin/env bash
set -euo pipefail

LABEL="com.aether.server"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

if [ -f "$PLIST" ]; then
  launchctl unload "$PLIST" 2>/dev/null || true
  rm "$PLIST"
  echo "Uninstalled $LABEL"
else
  echo "$LABEL is not installed"
fi
