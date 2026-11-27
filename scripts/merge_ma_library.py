"""Current best flights of all 1000 episodes: library + accepted searched episodes. merge_base.py out_prefix res.jsonl:jobs.json ...
An episode is taken only if no aircraft is worse in goal, events or seconds than before, and (events, seconds, time) of the episode improves."""
import json,sys,numpy as np,pandas as pd; sys.path.insert(0,'scripts')
import select_ma_library as m
from ma_beam_plan import library_actions
EV=m.EV+m.SEC
out=sys.argv[1]; prev=sys.argv[2]
if prev=='lib':
    O='runs/ctde/rec_'; ref=m.load(O+'dft12d'); runs={n:m.load(O+n) for n in ('step_02500307','step_03000190','step_04000497')}; src=m.choose(ref,runs)
    lib=pd.concat([(runs[n] if n else ref)[lambda d:d.episode.isin(src.index[src==n])] for n in src.unique()]).sort_index()
    F={e:[{k:float(r[k]) for k in EV+['waypoint_reached','flight_time']} for _,r in g.sort_index().iterrows()] for e,g in lib.groupby('episode')}
    acts=library_actions('runs/ctde/lib3.npz')
else:
    z=np.load(prev+'.npz'); acts=library_actions(prev+'.npz'); F={int(k):v for k,v in json.load(open(prev+'.json')).items()}
K=lambda fl:(sum(f[k] for f in fl for k in m.EV),sum(f[k] for f in fl for k in m.SEC),sum(f['flight_time'] for f in fl)); taken=rej=0
for a in sys.argv[3:]:
    r,j=a.split(':'); J={x['ep']:x for x in json.load(open(j))}
    for x in map(json.loads,open(r)):
        e,fl=x['ep'],x['flights']; b=F[e]
        ok=all(f['waypoint_reached']>=g['waypoint_reached'] and all(f[k]<=g[k]+1e-6 for k in EV) for f,g in zip(fl,b))
        if ok and K(fl)<K(b):
            F[e]=fl; taken+=1
            for k in range(10): acts[e*10+k]=np.array(J[e]['acts'][str(k)] if len(J[e]['acts'][str(k)]) else acts[e*10+k])
        else: rej+=1
fl=[f for e in F for f in F[e]]; n=len(fl); cl=sum(f['waypoint_reached']>.5 and sum(f[k] for k in m.EV)==0 for f in fl)
print(f"taken {taken}, rejected {rej} | flights {n} clean {cl} goal {sum(f['waypoint_reached'] for f in fl):.0f} RA events {sum(f['restricted_area_events'] for f in fl):.0f} intr {sum(f['intrusion_events'] for f in fl):.0f} sector {sum(f['sector_exit_events'] for f in fl):.0f} RA s {sum(f['time_in_restricted_area'] for f in fl)/n:.4f} time {sum(f['flight_time'] for f in fl)/n:.2f}")
fs=sorted(acts); np.savez(out+'.npz',flight=np.concatenate([np.full(len(acts[f]),f) for f in fs]),act=np.concatenate([np.asarray(acts[f]) for f in fs])); json.dump(F,open(out+'.json','w'))
