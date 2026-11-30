---
title: ATC Scenario Studio
emoji: ✈️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Draw an airspace and watch trained ATC networks fly it
---

# ATC Scenario Studio

Draw a sector and restricted areas, drop in aircraft with a start and a goal, and watch a trained network resolve
the conflicts in the BlueSky simulator. Built on the networks of a BlueSky-Gym AI4REAL-NET competition entry.

**How to play**
- Drag **Restricted area** or **Aircraft** from the panel onto the map.
- Drag any corner, area, start (filled dot) or goal (ring) to move it. Double-click an edge to add a corner, a corner
  to remove it. Click an item and press Delete to remove it.
- Choose the **multi-agent** or **single-agent** network and press **Fly it**. The replay shows each aircraft with
  its 2.5 NM ring; it turns red from the moment it has a violation.

A flight is **clean** when it reaches its goal with no other aircraft within 5 NM (centre to centre), without
entering a restricted area and without leaving the sector. The networks were trained on sectors of
15,000–18,600 NM², five restricted areas, legs of 50–95 NM and starts at least 10 NM apart; the page warns when a
scenario is outside that range.

Runs are queued and flown one at a time on CPU; a run takes a few seconds (about 10 s for ten aircraft). A GPU
does not make it faster: the time goes into the BlueSky simulation, not the network (10.1 s on CPU, 9.9 s on CUDA
for ten aircraft), so the Space runs on CPU hardware.

## Quick start

1. Press **Random scenario**: a sector, five restricted areas and aircraft drawn from the training generator.
2. Keep **Multi-agent** selected and press **Fly it**.
3. Watch the replay (▶, speed 0.5×–4×). The result table shows each aircraft as **clean** with its flight time, or
   lists what went wrong (no goal, separation, area, sector exit). **Download run** saves the scenario and the
   result as JSON.
4. Now change something: drag an area onto a flight path, or move two starts close together, and fly it again.

One aircraft flies the single-agent environment (the other traffic is scripted), two or more aircraft fly the
multi-agent one with one shared network.

## How to test it

**In the browser** (about a minute):
- **Random scenario** → **Fly it**: every aircraft should reach its goal, normally all **clean**.
- **Single-agent** with one aircraft: the network flies its aircraft among scripted intruders.
- Drag a start right next to a restricted area, or make a leg very short or very long: the page warns (⚠) that the
  scenario is outside the training range. What the network does there says nothing about its competition score.

**From the command line** (replace the URL with this Space's direct URL, shown under ⋮ → *Embed this Space*):
```bash
URL=https://somnathab3-atc-scenario-studio.hf.space
curl -s "$URL/envelope"                                   # the training range the page checks against
curl -s "$URL/generate?seed=3&agents=3" > scenario.json   # a scenario from the training generator
python - <<'EOF' > request.json
import json; g = json.load(open("scenario.json"))
print(json.dumps({"network": "ma", "sector": g["sector"], "obstacles": g["obstacles"], "agents": g["agents"]}))
EOF
curl -s -X POST -H 'Content-Type: application/json' --data @request.json "$URL/run" \
  | python -c "import json,sys; m=json.load(sys.stdin)['metrics']; [print(k, v['waypoint_reached'], v['intrusion_events'], v['flight_time']) for k,v in m.items()]"
```
Each line is one aircraft: goal reached (1.0), intrusion events (0.0 is clean), flight time in seconds. Use
`"network": "sa"` with one aircraft for the single-agent network.

**Run it locally** (from a clone of [the GitHub repository](https://github.com/Somnathab3/Bluesky-RL)):
```bash
python scripts/scenario_studio.py                 # http://localhost:8000
docker build -f space/Dockerfile -t atc-studio . && docker run --rm -p 7860:7860 atc-studio   # http://localhost:7860
```
