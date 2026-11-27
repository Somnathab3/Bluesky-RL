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

Runs are queued and flown one at a time on CPU; a run takes a few seconds.
