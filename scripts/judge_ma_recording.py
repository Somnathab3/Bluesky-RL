"""judge_ma_recording.py <network recording stem> [<library recording stem>]: the network's BlueSky flights against the flight library, flight by flight; writes the episodes that got worse."""
import json, sys
import numpy as np
sys.path.insert(0, 'scripts')
import select_ma_library as m

d = m.load(sys.argv[1]); T = m.load(sys.argv[2] if len(sys.argv) > 2 else 'runs/ma42/teacher_rec'); ev, sec = m.EV, m.SEC
cl = lambda x: (x.waypoint_reached > .5) & (x[ev].sum(axis=1) == 0)
key = lambda x: (int(cl(x).sum()), int(x.waypoint_reached.sum()), int(x.intrusion_events.sum()), int(x.restricted_area_events.sum()), int(x.sector_exit_events.sum()),
                 round(float(x.time_in_restricted_area.mean()), 4), round(float(x.intrusion_time.mean()), 4), round(float(x.flight_time.mean()), 2))
print('clean, goal, intr ev, RA ev, sector, RA s, intr s, time:', key(d), '| teacher', key(T))
worse = (d.waypoint_reached < T.waypoint_reached) | (d[ev].values > T[ev].values).any(1) | (d[sec].values > T[sec].values + 1e-6).any(1)
b = sorted(int(x) for x in d.episode[worse].unique())
same = ((d.flight_time == T.flight_time) & (d[ev].values == T[ev].values).all(1)).groupby(d.episode).all()
print('episodes flown exactly as the teacher', int(same.sum()), '| broken (any aircraft worse)', len(b)); json.dump(b, open(sys.argv[1] + '_broken.json', 'w'))
