"""E08b.1: held-out ResPlan route/scale/footprint transfer pilot.
Run at SafeRetrofit root. No geometry repair, no retrofit/clinical claims.
Per-plan atomic checkpoints; --resume requires identical input manifest.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / 'scripts' / 'datasets'))
import resplan_topology_pilot as topo
import resplan_pilot as p
from resplan_metric_pilot import COMMIT, component_grid
from shapely.geometry import LineString, box
from shapely.ops import unary_union
import shapely

RADII = (.20, .25, .35)
SCALES = (.95, 1., 1.05)
STEPS = (.10, .05)
OUT = Path('results/E08/resplan_holdout_pilot')
DATA = Path('data/external/ResPlan')
LIMIT = ('Geometry transfer only; dataset-derived floorplan, estimated scale, no furniture, '
         'measured doors, thresholds, lighting, materials, construction, clinical outcomes or '
         'retrofit optimization. Fixed room-interior anchors at 0.20 m disk and smallest scale; '
         'larger disk anchor failures do not prove room inaccessibility. Polygon erosion and '
         'grid routing are numerical approximations; failed grid search is not proof of no path. '
         'Official test split sampled without replacement; no replacements for failures.')


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def evaluate(model, anchors, radius, mult):
    scale = model['scale'] * mult
    free = model['free']
    safe = unary_union(p.parts(free.buffer(-(radius+topo.MARGIN_M)/scale, quad_segs=32)))
    a,b = anchors
    if a is None or b is None or not safe.covers(a) or not safe.covers(b):
        reason = 'NO_ANCHOR_CLEARANCE'
    elif not any(g.covers(a) and g.covers(b) for g in p.parts(safe)):
        reason = 'DISCONNECTED'
    else:
        reason = None
    row = dict(radius_m=radius, scale_multiplier=mult, meters_per_raw_unit=scale,
               geometry_status='PASS', connectivity=reason or 'CONNECTED',
               walkable_area_m2=free.area*scale**2, safe_area_m2=safe.area*scale**2,
               bedroom=model['bed'][0], bathroom=model['bath'][0])
    routes = {}
    for tag, step in zip(('coarse','fine'), STEPS):
        coords, status = (None, reason) if reason else component_grid(safe, a, b, step/scale)
        row[tag+'_length_m'] = None
        row[tag+'_clearance_m'] = None
        if coords:
            line=LineString(coords)
            clearance=line.distance(free.boundary)*scale
            if not free.covers(line) or clearance < radius-1e-8:
                status='SWEEP_FAILED'
            else:
                row[tag+'_length_m']=line.length*scale
                row[tag+'_clearance_m']=clearance
                routes[tag]=line
        row[tag+'_status']=status
    return row,safe,routes


def process(plan, pid, out):
    rows=[]
    try:
        model=topo.prepare_once(plan)
        anchors=topo.fixed_anchors(model)
    except (ValueError, TypeError, KeyError, shapely.errors.GEOSException) as exc:
        return [dict(plan_id=pid,radius_m=r,scale_multiplier=s,geometry_status='REJECTED',
                     connectivity='NOT_EVALUATED',coarse_status='GEOMETRY_REJECTED',
                     fine_status='GEOMETRY_REJECTED',error=str(exc)) for r in RADII for s in SCALES]
    for r in RADII:
        for s in SCALES:
            try:
                result=evaluate(model,anchors,r,s)
                row=result[0]
                # Preserve nominal scale geometry for the original IFC adapter.
                if r==.20 and s==1. and row['fine_status']=='PASS':
                    try:
                        topo.export(model,anchors,result,out/'geometry'/f'{pid}.geojson',pid)
                    except (ValueError,shapely.errors.GEOSException) as exc:
                        row.update(metric_export_status='EXPORT_ERROR',metric_export_error=str(exc))
            except (ValueError,shapely.errors.GEOSException) as exc:
                row=dict(radius_m=r,scale_multiplier=s,geometry_status='PASS',
                         connectivity='NUMERICAL_ERROR',coarse_status='NUMERICAL_ERROR',
                         fine_status='NUMERICAL_ERROR',error=str(exc))
            rows.append(dict(plan_id=pid,**row))
    return rows


def validate(rows,pid):
    need(len(rows)==9 and all(x['plan_id']==pid for x in rows),'Bad checkpoint identity')
    need({(x['radius_m'],x['scale_multiplier']) for x in rows}=={(r,s) for r in RADII for s in SCALES},'Bad checkpoint coverage')
    for x in rows:
        for t in ('fine','coarse'):
            if x[t+'_status']=='PASS':
                need(x[t+'_clearance_m']>=x['radius_m']-1e-8 and x[t+'_length_m']>0,'Invalid accepted route')


def summarize(groups):
    rows=[x for g in groups for x in g]
    nominal=[x for x in rows if x['scale_multiplier']==1.]
    monotonic=[]
    stable=[]
    exported=[]
    for g in groups:
        pid=g[0]['plan_id']; lookup={(x['radius_m'],x['scale_multiplier']):x for x in g}
        # Connectivity, not grid success, should be monotone for fixed anchors.
        def check(seq, axis):
            statuses=[x['connectivity'] for x in seq]
            if all(v in ('CONNECTED','DISCONNECTED','NO_ANCHOR_CLEARANCE') for v in statuses):
                bits=[v=='CONNECTED' for v in statuses]
                if bits!=sorted(bits): monotonic.append(dict(plan_id=pid,axis=axis,states=statuses))
        for r in RADII: check([lookup[r,s] for s in SCALES],f'scale_radius_{r}')
        for s in SCALES: check([lookup[r,s] for r in reversed(RADII)],f'radius_scale_{s}')
        if all(x['fine_status']=='PASS' and x['coarse_status']=='PASS' for x in g): stable.append(pid)
        if lookup[.20,1.].get('metric_export_status')=='PASS': exported.append(pid)
    return dict(selected_plans=len(groups),scenario_rows=len(rows),
        nominal_by_radius={str(r):dict(Counter(x['fine_status'] for x in nominal if x['radius_m']==r)) for r in RADII},
        by_radius_scale={f'{r}_{s}':dict(Counter(x['fine_status'] for x in rows if x['radius_m']==r and x['scale_multiplier']==s)) for r in RADII for s in SCALES},
        rejected_plans=sum(g[0]['geometry_status']=='REJECTED' for g in groups),
        grid_status_disagreements=sum(x['coarse_status']!=x['fine_status'] for x in rows),
        stable_all_radii_scales_grids=len(stable),stable_ids=stable,
        nominal_exported_ids=exported,connectivity_monotonicity_violations=monotonic,limitations=LIMIT)


def self_test():
    import tempfile
    # 0.60 m doorway: smaller disk passes, larger disk cannot connect.
    plan=dict(id=1,area=18.6,bedroom=box(0,0,3,3),bathroom=box(3.2,0,6.2,3),
              door=box(3,1.2,3.2,1.8),wall=unary_union([box(3,0,3.2,1.2),box(3,1.8,3.2,3)]))
    with tempfile.TemporaryDirectory() as d:
        out=Path(d);(out/'geometry').mkdir()
        rows=process(plan,1,out);validate(rows,1)
        q={(x['radius_m'],x['scale_multiplier']):x for x in rows}
        need(q[.20,1.]['fine_status']=='PASS','Small disk should pass')
        need(q[.35,1.]['connectivity']=='DISCONNECTED','Large disk should fail')
        need(q[.20,1.]['metric_export_status']=='PASS','Export failed')
        need(not summarize([rows])['connectivity_monotonicity_violations'],'Monotonicity failure')
        bad=process(dict(plan,bathroom=None),2,out);validate(bad,2)
        need(all(x['fine_status']=='GEOMETRY_REJECTED' for x in bad),'Missing room rejection failed')
        write(out/'checkpoint.json',rows);need(read(out/'checkpoint.json')==rows,'Checkpoint roundtrip')
    print('PASS: fixed anchors, 9 scenarios, narrow doorway, export, rejection, checkpoint')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--n',type=int,default=50);ap.add_argument('--seed',type=int,default=2029)
    ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    if a.self_test: self_test();return
    from inspect_resplan import GeometryUnpickler
    split=read(DATA/'split.json');test=sorted(map(int,split['test']));train=set(map(int,split['train']))
    need(len(test)==len(set(test)) and not set(test)&train,'Split overlap or duplicates')
    val=split.get('val',split.get('validation',[]));need(not set(test)&set(map(int,val)),'Validation overlap')
    need(1<=a.n<=len(test),'Invalid sample size')
    ids=random.Random(a.seed).sample(test,a.n)
    old=read(Path('results/datasets/resplan_pilot/selected_ids.json'))
    need(not set(ids)&set(map(int,old['ids'])),'Development overlap')
    commit=subprocess.check_output(['git','-C',str(DATA),'rev-parse','HEAD'],text=True).strip()
    need(commit==COMMIT,'Unexpected dataset commit')
    manifest=dict(ids=ids,split='test',seed=a.seed,n=a.n,commit=commit,radii=list(RADII),scales=list(SCALES),steps=list(STEPS),
                  input_sha256={str(f):digest(f) for f in (DATA/'split.json',DATA/'ResPlan.pkl',Path(__file__),Path(topo.__file__),Path(p.__file__),Path(sys.modules['resplan_metric_pilot'].__file__))})
    out=a.output;mf=out/'manifest.json'
    if a.resume:
        need(mf.exists() and read(mf)==manifest,'Resume manifest mismatch')
    else:
        out.mkdir(parents=True,exist_ok=False);write(mf,manifest)
    for folder in ('geometry','checkpoints'): (out/folder).mkdir(exist_ok=True)
    with (DATA/'ResPlan.pkl').open('rb') as f: data=GeometryUnpickler(f).load()
    selected=set(ids);plans={}
    for plan in data:
        pid=int(plan['id'])
        if pid in selected:
            need(pid not in plans,'Duplicate plan ID');plans[pid]=plan
    need(set(plans)==selected,'Selected IDs missing')
    groups=[]
    for i,pid in enumerate(ids,1):
        cp=out/'checkpoints'/f'{pid}.json'
        if a.resume and cp.exists(): rows=read(cp)
        else: rows=process(plans[pid],pid,out);validate(rows,pid);write(cp,rows)
        validate(rows,pid)
        if any(x.get('metric_export_status')=='PASS' for x in rows):
            need((out/'geometry'/f'{pid}.geojson').is_file(),'Missing geometry export')
        groups.append(rows)
        print(f'[{i}/{a.n}] {pid}: '+str(dict(Counter(x['fine_status'] for x in rows))),flush=True)
    rows=[x for g in groups for x in g];fields=list(dict.fromkeys(k for x in rows for k in x))
    with (out/'route_scenarios.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    summary=summarize(groups);write(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
