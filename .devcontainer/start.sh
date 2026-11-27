#!/usr/bin/env bash
# Start the Scenario Studio on port 8000 unless it is already running. Detached (setsid) so it survives the
# lifecycle command that launches it; log in /tmp/studio.log.
cd "$(dirname "$0")/.."
if curl -s -o /dev/null http://localhost:8000/envelope; then
  echo "Scenario Studio already running on port 8000"
else
  setsid nohup python scripts/scenario_studio.py --host 0.0.0.0 --port 8000 --device cpu > /tmp/studio.log 2>&1 < /dev/null &
  echo "Scenario Studio starting on port 8000 (log: /tmp/studio.log)"
fi
