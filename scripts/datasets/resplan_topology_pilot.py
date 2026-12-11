"""E00 ResPlan topology-stable paired scale pilot. Run from SafeRetrofit root.
Uses original dataset coordinates for topology and navigation; all physical
radius/step values converted to raw units. Writes separate results. No repairs.
"""
import argparse
import csv
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, box, shape
from shapely.ops import unary_union
from shapely.validation import explain_validity
import resplan_pilot as p
from resplan_metric_pilot import GROSS_KEYS, METHOD, COMMIT, component_grid

MULTIPLIERS = (0.95, 1.0, 1.05)
STEPS = (0.10, 0.05)
RADIUS = 0.20
# Small conservative geometric clearance margin, not a clinical parameter.
MARGIN_M = 0.0001


def prepare_once(plan):
    parts = [(key, i, g) for key in sorted(set(GROSS_KEYS) | set(p.BARRIER_KEYS))
             for i, g in enumerate(p.parts(plan.get(key)))]
    for key, i, g in parts:
        if not g.is_valid or not math.isfinite(g.area) or g.area <= 0:
            raise ValueError(f'{key}[{i}]: {explain_validity(g)}')
    gross = unary_union([g for k, _, g in parts if k in GROSS_KEYS])
    area = float(plan['area'])
    if gross.is_empty or not math.isfinite(area) or area <= 0 or gross.area <= 0:
        raise ValueError('Invalid listed or gross area')
    scale = math.sqrt(area / gross.area)
    x0, y0, _, _ = gross.bounds
    # Door-contact tolerance fixed at nominal scale across the scenarios.
    old_eps = p.EPS
    try:
        p.EPS = 1e-7 / scale
        rooms, doors, accepted, barriers, free, info = p.prepare(plan)
    finally:
        p.EPS = old_eps
    bed = max((r for r in rooms if r[1] == 'bedroom'), key=lambda r:r[2].area)
    bath = max((r for r in rooms if r[1] == 'bathroom'), key=lambda r:r[2].area)
    return dict(scale=scale, origin=(x0,y0), rooms=rooms, doors=doors,
                accepted=accepted, barriers=barriers, free=free, info=info,
                bed=bed, bath=bath)


def erode(domain, scale):
    return unary_union(p.parts(domain.buffer(-(RADIUS+MARGIN_M)/scale, quad_segs=32)))


def fixed_anchors(model):
    # Anchor at the most restrictive scale when possible; if none exists, use
    # an interior point in the original free space and test clearance per scenario.
    strict = erode(model['free'], model['scale']*min(MULTIPLIERS))
    anchors = []
    for room in (model['bed'], model['bath']):
        a = p.anchor(room[2], strict)
        if a is None:
            a = p.anchor(room[2], model['free'])
        anchors.append(a)
    return anchors


def scenario(model, anchors, multiplier):
    s = model['scale']*multiplier
    free = model['free']
    safe = erode(free, s)
    a, b = anchors
    reason = None
    if a is None or b is None or not safe.covers(a) or not safe.covers(b):
        reason = 'NO_ANCHOR_CLEARANCE'
    elif not any(g.covers(a) and g.covers(b) for g in p.parts(safe)):
        reason = 'DISCONNECTED'
    row = dict(scale_multiplier=multiplier, meters_per_raw_unit=s,
               geometry_status='PASS', connectivity=reason or 'CONNECTED',
               safe_area_m2=safe.area*s*s, walkable_area_m2=free.area*s*s,
               bedroom=model['bed'][0], bathroom=model['bath'][0])
    routes = {}
    for tag, step in zip(('coarse','fine'), STEPS):
        route, status = (None, reason) if reason else component_grid(safe, a, b, step/s)
        row[f'{tag}_status'] = status
        row[f'{tag}_length_m'] = None
        row[f'{tag}_clearance_m'] = None
        if route:
            line = LineString(route)
            # Independent exact planar distance to the original free-space boundary.
            clearance = line.distance(free.boundary)*s
            if not free.covers(line) or clearance < RADIUS-1e-8:
                row[f'{tag}_status'] = 'SWEEP_FAILED'
            else:
                row[f'{tag}_length_m'] = line.length*s
                row[f'{tag}_clearance_m'] = clearance
                routes[tag] = line
    return row, safe, routes


def export(model, anchors, result, path, pid):
    row, safe, routes = result
    s = row['meters_per_raw_unit']; x0,y0 = model['origin']
    transform = [s,0,0,s,-s*x0,-s*y0]
    features = []
    def add(g, **props):
        if g is None or g.is_empty: return
        features.append(p.feature(affine_transform(g, transform), **props))
    for name, kind, geom in model['rooms']:
        add(geom,layer='room',name=name,category=kind)
    for kind, geom in model['barriers']:
        add(geom,layer='barrier',category=kind)
    for geom in model['doors']:
        add(geom,layer='door',accepted=any(geom.equals(q) for q in model['accepted']))
    add(model['free'],layer='walkable'); add(safe,layer='center_space')
    for name, geom in zip(('start','goal'),anchors): add(geom,layer='anchor',name=name)
    for tag, geom in routes.items(): add(geom,layer='route',resolution=tag)
    invalid = [i for i,f in enumerate(features) if not shape(f['geometry']).is_valid]
    # Keep navigation results distinct from a metric serialization failure.
    row['metric_export_status'] = 'INVALID_TRANSFORMED_FEATURE' if invalid else 'PASS'
    row['metric_invalid_feature_indices'] = ';'.join(map(str,invalid))
    if invalid: return None
    path.write_text(json.dumps(dict(type='FeatureCollection',properties=dict(
        source='ResPlan',plan_id=pid,units='m',metric_estimated=True,license='CC BY 4.0',
        attribution='ResPlan dataset authors',commit=COMMIT,scale_method=METHOD,
        meters_per_raw_unit=s,raw_origin=[x0,y0],scale_multiplier=row['scale_multiplier']),
        features=features),allow_nan=False))
    return features


def self_test():
    p.self_test()
    # Known metric case and translated raw-coordinate representation.
    metric=dict(id=1,area=18.6,bedroom=box(0,0,3,3),bathroom=box(3.2,0,6.2,3),
                door=box(3,1.05,3.2,1.95),wall=unary_union([box(3,0,3.2,1.05),box(3,1.95,3.2,3)]))
    raw={k:affine_transform(v,[20,0,0,20,100,200]) if hasattr(v,'geom_type') else v for k,v in metric.items()}
    m=prepare_once(raw); a=fixed_anchors(m)
    assert math.isclose(m['scale'],.05,abs_tol=1e-10)
    for scale in MULTIPLIERS:
        row,_,_=scenario(m,a,scale)
        assert row['fine_status']=='PASS' and row['fine_clearance_m']>=RADIUS-1e-8,row
    # Narrow doorway cannot pass at small scale but can at large scale.
    narrow=dict(metric,door=box(3,1.30,3.2,1.70),wall=unary_union([box(3,0,3.2,1.30),box(3,1.70,3.2,3)]))
    n=prepare_once(narrow); an=fixed_anchors(n)
    result=[scenario(n,an,k)[0]['connectivity'] for k in MULTIPLIERS]
    assert result[0]=='DISCONNECTED' and result[2]=='CONNECTED',result
    # A solid wall remains a barrier at every scale.
    blocked=prepare_once(dict(metric,wall=box(3,0,3.2,3)))
    ab=fixed_anchors(blocked)
    assert all(scenario(blocked,ab,k)[0]['connectivity']=='DISCONNECTED' for k in MULTIPLIERS)
    print('[PASS] known scale, fixed anchors, paired clearance, narrow door, solid barrier')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--output',default='results/datasets/resplan_topology_pilot')
    ap.add_argument('--plots',type=int,default=8); args=ap.parse_args()
    if args.self_test: self_test(); return
    from inspect_resplan import GeometryUnpickler
    root=Path('data/external/ResPlan'); base=Path('results/datasets')
    selection=json.loads((base/'resplan_pilot/selected_ids.json').read_text())
    ids=list(map(int,selection['ids'])); assert len(ids)==len(set(ids))==50
    assert selection['radius_m']==RADIUS and selection['steps_m']==list(STEPS)
    assert set(ids)<=set(json.loads((root/'split.json').read_text())['train'])
    assert subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==COMMIT
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists(): raise FileExistsError('Choose a fresh output directory')
    geo=out/'geometry';geo.mkdir(exist_ok=True); figs=out/'figures';figs.mkdir(exist_ok=True)
    with (root/'ResPlan.pkl').open('rb') as f: data=GeometryUnpickler(f).load()
    plans={int(r['id']):r for r in data if int(r['id']) in set(ids)}; assert set(plans)==set(ids)
    old={}
    for mult,folder in zip(MULTIPLIERS,('resplan_scale_minus5','resplan_metric_pilot','resplan_scale_plus5')):
        with (base/folder/'pilot_summary.csv').open() as f:
            for r in csv.DictReader(f): old[(int(r['plan_id']),mult)]=r
    rows=[]; plots=0
    for idx,pid in enumerate(ids):
        try:
            model=prepare_once(plans[pid]); failure=None
        except (ValueError,shapely.errors.GEOSException) as exc:
            failure=str(exc)
        anchor_error=None
        if failure is None:
            try:
                anchors=fixed_anchors(model)
            except (ValueError,shapely.errors.GEOSException) as exc:
                anchor_error=str(exc)
        for mult in MULTIPLIERS:
            previous=old.get((pid,mult),{})
            row=dict(plan_id=pid,scale_multiplier=mult,old_fine_status=previous.get('fine_status'),old_error=previous.get('error'))
            if failure is not None:
                row.update(geometry_status='REJECTED',coarse_status='GEOMETRY_REJECTED',fine_status='GEOMETRY_REJECTED',error=failure)
            elif anchor_error is not None:
                row.update(geometry_status='PASS',coarse_status='NUMERICAL_ERROR',fine_status='NUMERICAL_ERROR',error=anchor_error)
            else:
                try:
                    result=scenario(model,anchors,mult); row.update(result[0])
                except (ValueError,shapely.errors.GEOSException) as exc:
                    row.update(geometry_status='PASS',coarse_status='NUMERICAL_ERROR',fine_status='NUMERICAL_ERROR',error=str(exc))
                else:
                    if mult==1.0:
                        try:
                            features=export(model,anchors,result,geo/f'{pid}.geojson',pid)
                            row.update(result[0])
                            if features and plots<args.plots:
                                p.plot(features,figs/f'{pid}.png',pid,row['fine_status']); plots+=1
                        except (ValueError,shapely.errors.GEOSException) as exc:
                            row.update(metric_export_status='EXPORT_ERROR',metric_export_error=str(exc))
            rows.append(row)
        print(f'[{idx+1}/50] {pid}: '+ ' / '.join(r['fine_status'] for r in rows[-3:]),flush=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'paired_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    by_id={i:[r for r in rows if r['plan_id']==i] for i in ids}
    monotonic=[]
    for pid, group in by_id.items():
        states=[r.get('connectivity') for r in group]
        if all(v in ('CONNECTED','DISCONNECTED','NO_ANCHOR_CLEARANCE') for v in states):
            connected=[v=='CONNECTED' for v in states]
            if connected!=sorted(connected):monotonic.append(pid)
    stable=[i for i,g in by_id.items() if all(r['fine_status']=='PASS' and r['coarse_status']=='PASS' for r in g) and g[1].get('metric_export_status')=='PASS']
    summary=dict(selected=len(ids),fixed_geometry_rejected=sum(g[0]['geometry_status']=='REJECTED' for g in by_id.values()),
                 geometry_status_disagreements=sum(len({r['geometry_status'] for r in g})>1 for g in by_id.values()),
                 connectivity_monotonicity_violations=monotonic,stable_pass_all_scales_and_grids=len(stable),stable_ids=stable,
                 by_scale={str(k):dict(Counter(r['fine_status'] for r in rows if r['scale_multiplier']==k)) for k in MULTIPLIERS},
                 nominal_export_status=dict(Counter(r.get('metric_export_status','NOT_ATTEMPTED') for r in rows if r['scale_multiplier']==1)),
                 nominal_grid_disagreements=sum(r['fine_status']!=r['coarse_status'] for r in rows if r['scale_multiplier']==1))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    (out/'stable_ids.json').write_text(json.dumps(stable,indent=2))

if __name__=='__main__':main()
