"""E01d: scenario-based X9/X12 assignments on verified E01b routes.
No measured shoe-floor material database is implied. No falls or injuries predicted.
Run from SafeRetrofit root. Does not modify E01a/b/c outputs.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from collections import Counter
import pandas as pd
import yaml
from shapely.geometry import LineString, box, shape
from shapely.ops import unary_union

STRUCT = Path('results/E01/structural_pilot')
FIX = Path('results/E01/fixture_pilot')
OUT = Path('results/E01/material_pilot')
EPS = 1e-7
# Static friction scenarios within Izumi et al.'s simulated range, NOT
# experimentally measured flooring values, distributions or safety thresholds.
FRICTION = {'low': 0.15, 'intermediate': 0.30, 'high': 0.60}
# Conditional peak force attenuation relative to rigid reference, not injury RR.
ATTENUATION = {'standard': 0.0, 'impact_absorbing': 0.35}
ATTENUATION_SENSITIVITY = {'standard': [0.0], 'impact_absorbing': [0.0, 0.20, 0.35, 0.45]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def interval_union(intervals, length):
    out=[]
    for a,b in sorted(intervals):
        a,b=float(a),float(b)
        if not (math.isfinite(a) and math.isfinite(b) and -EPS<=a<=b<=length+EPS):
            raise ValueError(f'Invalid route interval {(a,b)} for {length}')
        a,b=max(0.,a),min(length,b)
        if b-a<=EPS: continue
        if out and a<=out[-1][1]+EPS: out[-1][1]=max(out[-1][1],b)
        else: out.append([a,b])
    return out


def intervals(line, footprint):
    # Segment-local projection preserves repeated visits to the same footprint.
    hits=[];offset=0.
    coords=list(line.coords)
    for a,b in zip(coords,coords[1:]):
        seg=LineString([a,b]);L=seg.length
        if L<=EPS: continue
        hit=seg.intersection(footprint)
        parts=[hit] if hit.geom_type=='LineString' else list(getattr(hit,'geoms',[]))
        for p in parts:
            if p.geom_type=='LineString' and p.length>EPS:
                from shapely.geometry import Point
                u,v=sorted(seg.project(Point(x)) for x in (p.coords[0],p.coords[-1]))
                hits.append([offset+u,offset+v])
        offset+=L
    return interval_union(hits,line.length)


def threshold_footprint(d):
    x,y=map(float,d['center']);half=float(d['width'])/2
    # E01a/E00 wall thickness = 0.12 m; the threshold solid spans the opening.
    # Treat even a zero-height doorway interface as an unknown contact surface.
    if d['orientation']=='vertical': return box(x-.06,y-half,x+.06,y+half)
    if d['orientation']=='horizontal': return box(x-half,y-.06,x+half,y+.06)
    raise ValueError('Unknown door orientation')


def segment_route(line, cfg, feat):
    L=line.length
    if L<=EPS or not line.is_valid: raise ValueError('Invalid route')
    features={'door_interface':unary_union([threshold_footprint(d) for d in cfg['doors']]),
              'transition_interface':shape(feat['transition_interface']),
              'rug':unary_union([shape(o['footprint']) for o in feat['floor_features'] if o['name']=='rug_proxy'])}
    spans={k:intervals(line,p) for k,p in features.items()}
    # Cross-check recorded E01b exposures. A flat transition still has an interface.
    for k,field in [('rug','rug_intervals_m'),('transition_interface','transition_intervals_m')]:
        expected=interval_union(feat[field],L)
        actual=spans[k]
        if len(expected)!=len(actual) or any(abs(a-b)>EPS for p,q in zip(expected,actual) for a,b in zip(p,q)):
            raise ValueError(f'{k}: E01b crossing interval mismatch')
    cuts=sorted({0.,L,*[v for s in spans.values() for pair in s for v in pair]})
    rows=[]
    for a,b in zip(cuts,cuts[1:]):
        if b-a<=1e-12:continue
        mid=(a+b)/2
        tags=sorted(k for k,pairs in spans.items() if any(x<=mid<=y for x,y in pairs))
        surface='+'.join(tags) if tags else 'hard_floor'
        if rows and rows[-1]['surface']==surface:
            rows[-1]['end_m']=b;rows[-1]['length_m']=b-rows[-1]['start_m']
        else:rows.append(dict(start_m=a,end_m=b,length_m=b-a,surface=surface))
    if not math.isclose(sum(r['length_m'] for r in rows),L,abs_tol=EPS): raise ValueError('Route partition not exhaustive')
    return rows


def material_design(fid, segments, x9, x12):
    known=sum(s['length_m'] for s in segments if s['surface']=='hard_floor')
    total=sum(s['length_m'] for s in segments)
    return dict(material_id=f'{fid}__{x9}__{x12}',fixture_design_id=fid,X9=x9,X12=x12,
                hard_floor_static_mu=FRICTION[x9],hard_floor_force_attenuation=ATTENUATION[x12],
                hard_floor_peak_force_ratio=1-ATTENUATION[x12],
                hard_floor_route_m=known,unknown_surface_route_m=total-known,route_length_m=total,
                hard_floor_fraction=known/total,friction_evidence='ASSUMED_SCENARIO',
                impact_evidence='LITERATURE_INFORMED_SCENARIO',floor_compliance='UNKNOWN',status='PASS')


def self_test():
    cfg={'doors':[{'center':[2,0],'width':1.,'orientation':'vertical','threshold_m':.012}]}
    feat={'transition_interface':box(3,-.5,3.1,.5).__geo_interface__,
          'floor_features':[{'name':'rug_proxy','footprint':box(.5,-.5,1,.5).__geo_interface__}],
          'transition_intervals_m':[[3,3.1]],'rug_intervals_m':[[.5,1.]]}
    line=LineString([(0,0),(4,0)])
    rows=segment_route(line,cfg,feat)
    assert math.isclose(sum(s['length_m'] for s in rows),4.)
    assert math.isclose(sum(s['length_m'] for s in rows if s['surface']=='hard_floor'),3.28)
    assert len(intervals(LineString([(0,0),(4,0),(0,0)]),box(.5,-1,1,1)))==2
    feat['floor_features']=[];feat['rug_intervals_m']=[]
    removed=segment_route(line,cfg,feat)
    assert math.isclose(sum(s['length_m'] for s in removed if s['surface']=='hard_floor'),3.78)
    for x9,x12 in itertools.product(FRICTION,ATTENUATION):
        d=material_design('test',rows,x9,x12)
        assert d['hard_floor_static_mu']==FRICTION[x9]
        assert d['hard_floor_peak_force_ratio']==1-ATTENUATION[x12]
        assert d['floor_compliance']=='UNKNOWN'
    print('[PASS] exhaustive route partition, doorway interfaces, repeated crossings, rug removal, independent friction and impact assignments, unknown compliance')


def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--baseline-only',action='store_true');p.add_argument('--structural',type=Path,default=STRUCT);p.add_argument('--fixtures',type=Path,default=FIX);p.add_argument('--output',type=Path,default=OUT);a=p.parse_args()
    if a.self_test:self_test();return
    a.output.mkdir(parents=True,exist_ok=True)
    struct=pd.read_csv(a.structural/'candidates.csv');fix=pd.read_csv(a.fixtures/'candidates.csv')
    assert struct.candidate_id.is_unique and fix.design_id.is_unique
    struct=struct[(struct.status=='PASS')&(struct.ifc_status=='PASS')]
    if a.baseline_only:struct=struct[struct.baseline.astype(str).str.lower()=='true']
    fix=fix[fix.structural_id.isin(struct.candidate_id)].copy()
    if fix.empty:raise ValueError('No eligible candidates')
    features={}
    for text in (a.fixtures/'candidate_features.jsonl').read_text().splitlines():
        rec=json.loads(text)
        if rec['design_id'] in features:raise ValueError('Duplicate feature record')
        features[rec['design_id']]=rec
    dump(a.output/'material_registry.json',dict(schema_version=1,friction_type='static_coefficient_scenario',friction=FRICTION,attenuation=ATTENUATION,attenuation_sensitivity=ATTENUATION_SENSITIVITY,hard_floor_only=True,unknown_surface_policy='No coefficient or force attenuation assigned to rug, doorway or transition contact surfaces; never impute silently.',installation='Flush replacement assumption, no new height, stiffness or geometry; feasibility not established.',sources=[{'url':'https://doi.org/10.1038/s41598-024-81361-7','use':'Simulated static coefficient range 0.05–2.0; selected levels are study design assumptions.'},{'url':'https://pubmed.ncbi.nlm.nih.gov/23271146/','use':'Measured peak femoral neck force attenuation range 18.4–47.2% across tested safety floors; nominal 35% and 20/45% scenario values are not product estimates.'},{'url':'https://doi.org/10.1371/journal.pmed.1002843','use':'Clinical trial did not establish a significant injury reduction; no injury multiplier inferred from force.'},{'url':'https://www.access-board.gov/ada/guides/chapter-3-floor-and-ground-surfaces/','use':'No universal ADA numerical coefficient threshold.'}]))
    rows=[];errors=[];exposures=[];configs={};routes={}
    with (a.output/'route_surface_segments.jsonl').open('w') as out:
        for r in fix.itertuples(index=False):
            try:
                if r.status!='PASS':raise ValueError('Upstream fixture design not verified')
                cid=r.structural_id;fid=r.design_id;rid=r.route_id
                if cid not in configs:
                    cp=a.structural/'configs'/f'{cid}.yaml';rp=a.structural/'routes'/f'{cid}.json'
                    configs[cid]=(yaml.safe_load(cp.read_text()),hashlib.sha256(cp.read_bytes()+rp.read_bytes()).hexdigest())
                cfg,h=configs[cid]
                if rid not in routes:routes[rid]=json.loads((a.fixtures/'routes'/f'{rid}.json').read_text())
                model=routes[rid];feat=features[fid]
                assert model['status']==feat['status']=='PASS' and model['source_sha256']==feat['source_sha256']==h
                assert feat['route_id']==rid and model['route_id']==rid and model['units']==feat['units']=='m'
                line=shape(model['route']);free=shape(model['free'])
                if not free.covers(line) or line.distance(free.boundary)<float(model['radius_m'])-EPS:raise ValueError('Route clearance mismatch')
                if not math.isclose(line.length,float(r.route_length_m),abs_tol=EPS):raise ValueError('Route length mismatch')
                segments=segment_route(line,cfg,feat)
                rec=dict(fixture_design_id=fid,route_id=rid,structural_id=cid,source_sha256=h,units='m',segments=segments)
                out.write(json.dumps(rec,allow_nan=False)+'\n')
                for x9,x12 in itertools.product(FRICTION,ATTENUATION):
                    rows.append(dict(layout=r.layout,structural_id=cid,route_id=rid,X4=r.X4,X10=r.X10,X11=r.X11,**material_design(fid,segments,x9,x12)))
                hard=sum(s['length_m'] for s in segments if s['surface']=='hard_floor')
                exposures.append(dict(fixture_design_id=fid,layout=r.layout,route_length_m=line.length,hard_floor_route_m=hard,unknown_surface_route_m=line.length-hard,hard_floor_fraction=hard/line.length))
            except Exception as exc:errors.append(dict(fixture_design_id=r.design_id,error=repr(exc)))
    pd.DataFrame(rows).to_csv(a.output/'material_candidates.csv',index=False)
    pd.DataFrame(exposures).to_csv(a.output/'surface_exposure.csv',index=False)
    pd.DataFrame(errors,columns=['fixture_design_id','error']).to_csv(a.output/'errors.csv',index=False)
    n=len(fix);expected=n*len(FRICTION)*len(ATTENUATION)
    summary=dict(fixture_designs=n,verified_surface_partitions=len(exposures),expected_material_designs=expected,generated_material_designs=len(rows),failed_fixture_designs=len(errors),by_layout=dict(Counter(r['layout'] for r in rows)),hard_floor_fraction_min=min((r['hard_floor_fraction'] for r in exposures),default=None),hard_floor_fraction_max=max((r['hard_floor_fraction'] for r in exposures),default=None),source_sha256={str(p):digest(p) for p in [a.structural/'candidates.csv',a.fixtures/'candidates.csv',a.fixtures/'candidate_features.jsonl']},limitations='Static friction and force attenuation are scenarios only; no measured material distributions, fall probability, injury probability, construction feasibility, new IFC, lighting recomputation, or ResPlan retrofits. Unknown contact surfaces explicitly retained.')
    dump(a.output/'summary.json',summary);print(json.dumps(summary,indent=2))
    if errors or len(rows)!=expected:raise SystemExit(1)

if __name__=='__main__':main()
