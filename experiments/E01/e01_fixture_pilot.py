"""E01b: fixture-aware route planning and X4/X10/X11 scenario geometry.
Run at SafeRetrofit root, after E01a. No source files are modified.
All dimensions are explicit synthetic assumptions, not clinical/field measurements.
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import yaml
from shapely.geometry import Point, LineString, box, mapping, shape, Polygon
from shapely.ops import unary_union

ROOT = Path('results/E01/structural_pilot')
OUT = Path('results/E01/fixture_pilot')
RADIUS = .20
MARGIN = .0001
EPS = 1e-7
BAR_LEVELS = ('existing', 'toilet', 'additional')
TRANSITIONS = {'matched':0., 'small':.003, 'large':.010}
RUGS = {'existing':.012, 'secured':.006, 'removed':0.}


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False))


def polygons(g):
    if g.is_empty: return []
    if g.geom_type == 'Polygon': return [g]
    return [p for x in getattr(g,'geoms',[]) for p in polygons(x)]


def get_grid():
    # Reuse the E00 validated search implementation; no duplicate algorithm.
    sys.path.insert(0,str(Path('scripts/datasets').resolve()))
    from resplan_pilot import grid_route
    return grid_route


def clearance_route(free, start, goal, grid, radius=RADIUS, step=.05):
    safe=free.buffer(-(radius+MARGIN),quad_segs=32)
    if not safe.covers(start) or not safe.covers(goal):
        return 'NO_ANCHOR_CLEARANCE', None, None
    component=next((p for p in polygons(safe) if p.covers(start) and p.covers(goal)),None)
    if component is None: return 'DISCONNECTED',None,None
    coords,status=grid(component,start,goal,step)
    if status!='PASS': return status,None,None
    original=LineString(coords)
    # Greedy visibility shortcut; never crosses the eroded boundary.
    result=[coords[0]];i=0
    while i<len(coords)-1:
        j=len(coords)-1
        while j>i+1 and not component.covers(LineString([coords[i],coords[j]])):
            j-=1
        result.append(coords[j]);i=j
    line=LineString(result)
    if not free.covers(line) or line.distance(free.boundary)<radius-EPS:
        return 'SWEEP_FAILED',None,None
    return 'PASS',line,original.length


def item(name,kind,foot,z0,z1,**props):
    assert foot.is_valid and foot.area>0 and z1>z0
    return dict(name=name,kind=kind,footprint=foot,z_min_m=z0,z_max_m=z1,**props)


def rect(room):
    return box(room['x'],room['y'],room['x']+room['w'],room['y']+room['h'])


def fixtures(cfg,free):
    bed=next(s for s in cfg['spaces'] if s['type']=='bedroom')
    tx,ty=cfg['anchors']['toilet_zone'];sx,sy=cfg['anchors']['sink_zone']
    x,y=bed['x'],bed['y']
    # Match the previous E00 preview footprints, now used as hypothetical obstacles.
    objects=[item('bed_proxy','furniture',box(x+.2,y+2.65,x+2.2,y+3.65),0,.55),
             item('toilet_proxy','fixture',box(tx+.45,ty-.21,tx+1.,ty+.21),0,.80),
             item('sink_proxy','fixture',box(sx-.25,sy-.19,sx+.25,sy+.19),0,.85)]
    for o in objects:
        if not free.covers(o['footprint']): raise ValueError(o['name']+' outside free space')
    for a,b in itertools.combinations(objects,2):
        if a['footprint'].intersection(b['footprint']).area>EPS: raise ValueError('fixture overlap')
    return objects


def grab_bars(cfg,free,walls,level):
    if level=='existing': return [] # explicitly no bars in assumed baseline
    bath=next(s for s in cfg['spaces'] if s['type']=='bathroom')
    tx,ty=cfg['anchors']['toilet_zone']
    x0,y0,x1,y1=rect(bath).bounds
    # Right wall behind assumed toilet. Full rectangular footprint is a conservative
    # proxy for bar and brackets at support height, not detailed hardware geometry.
    xr=x1-.06
    length=.60; half=length/2
    options=[('rear_bar',box(xr-.09,ty-half,xr-.01,ty+half),box(xr+.005,ty-half,xr+.025,ty+half))]
    if level=='additional':
        # Choose the closer horizontal wall, but keep the same policy across designs.
        cx=min(max(tx+.55,x0+.06+half),x1-.06-half)
        low=y0+.06; high=y1-.06
        sides=[(ty-y0,'side_bar_lower',box(cx-half,low+.01,cx+half,low+.09),box(cx-half,low-.025,cx+half,low-.005)),
               (y1-ty,'side_bar_upper',box(cx-half,high-.09,cx+half,high-.01),box(cx-half,high+.005,cx+half,high+.025))]
        # An interior doorway can occupy the nearest wall. Select a backed
        # alternative rather than placing a grab bar across an opening.
        for _,name,foot,backing in sorted(sides,key=lambda a:(a[0],a[1])):
            if free.covers(foot) and walls.buffer(EPS).covers(backing):
                options.append((name,foot,backing));break
        else: raise ValueError('No backed side-bar location in template')
    bars=[]
    for name,foot,backing in options:
        if not free.covers(foot) or not walls.buffer(EPS).covers(backing):
            raise ValueError(name+': geometric wall backing not verified')
        bars.append(item(name,'grab_bar_proxy',foot,.84,.88,wall_backing_proxy=True,
                         structural_capacity='UNKNOWN',support_reach='NOT_EVALUATED'))
    return bars


def floor_features(cfg,free,hard,transition,rug):
    bx,by=cfg['anchors']['bed']
    # Fixed location in the bedroom, independent of candidate route; avoid double
    # counting door thresholds. Strip is an explicit synthetic raised transition.
    strip=box(bx+1.55,by-.45,bx+1.65,by+.45)
    rugfoot=box(bx+.40,by-.35,bx+1.00,by+.35)
    for name,p in [('transition',strip),('rug',rugfoot)]:
        if not free.covers(p) or p.intersection(hard).area>EPS:
            raise ValueError(name+' conflicts with room/fixture geometry')
    if strip.intersects(rugfoot): raise ValueError('floor feature overlap')
    features=[]
    # Matched is a flat material interface location, not a positive-height solid.
    if TRANSITIONS[transition]>0:
        features.append(item('transition_strip','traversable_floor_feature',strip,0,TRANSITIONS[transition],
                             state=transition,friction_change='UNKNOWN'))
    if rug!='removed':
        features.append(item('rug_proxy','traversable_floor_feature',rugfoot,0,RUGS[rug],
                             state=rug,edge_height_assumption_m=RUGS[rug],
                             attachment_assumed=(rug=='secured'),friction='UNKNOWN'))
    return features,strip,rugfoot


def route_intervals(line,foot):
    """Arc-length intervals traversing a footprint; preserve repeated crossings."""
    intervals=[];offset=0.
    for a,b in zip(line.coords,list(line.coords)[1:]):
        seg=LineString([a,b]); length=seg.length
        if length<=EPS: continue
        hit=seg.intersection(foot)
        parts=[hit] if hit.geom_type=='LineString' else list(getattr(hit,'geoms',[]))
        for p in parts:
            if p.geom_type=='LineString' and p.length>EPS:
                d=sorted([seg.project(Point(p.coords[0])),seg.project(Point(p.coords[-1]))])
                intervals.append((offset+d[0],offset+d[1]))
        offset+=length
    merged=[]
    for a,b in sorted(intervals):
        if merged and a<=merged[-1][1]+EPS: merged[-1][1]=max(merged[-1][1],b)
        else: merged.append([a,b])
    return merged


def serial(o):
    return {**{k:v for k,v in o.items() if k!='footprint'},'footprint':mapping(o['footprint'])}


def plot(path,free,walls,objects,old,new,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from shapely.plotting import plot_polygon
    fig,ax=plt.subplots(figsize=(9,6))
    for g,c in [(free,'#edf2f7'),(walls,'#475569')]:
        for p in polygons(g): plot_polygon(p,ax=ax,add_points=False,facecolor=c,edgecolor=c,alpha=.9)
    for o in objects:
        c={'furniture':'#b0a18b','fixture':'#8bbbd9','grab_bar_proxy':'#0d9488','traversable_floor_feature':'#d97706'}[o['kind']]
        plot_polygon(o['footprint'],ax=ax,add_points=False,facecolor=c,edgecolor=c,alpha=.8)
    ax.plot(*old.xy,'--',color='#b91c1c',label='Original centerline')
    if new is not None:
        ax.plot(*new.xy,color='#047857',label='Clearance-aware route')
    ax.set_aspect('equal');ax.set_xlabel('x (m)');ax.set_ylabel('y (m)');ax.set_title(title);ax.legend(loc='best');fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def self_test():
    # L-shaped environment where a point route can cut a corner.
    grid=get_grid()
    free=unary_union([box(0,0,4,1),box(3,0,4,4)])
    status,line,_=clearance_route(free,Point(.5,.5),Point(3.5,3.5),grid)
    assert status=='PASS' and line.distance(free.boundary)>=RADIUS-EPS
    status,_,_=clearance_route(box(0,0,4,.3),Point(.5,.15),Point(3.5,.15),grid)
    assert status=='NO_ANCHOR_CLEARANCE'
    free=unary_union([box(0,0,1,1),box(2,0,3,1)])
    assert clearance_route(free,Point(.5,.5),Point(2.5,.5),grid)[0]=='DISCONNECTED'
    line=LineString([(0,0),(3,0),(0,0)])
    assert route_intervals(line,box(1,-1,2,1))==[[1.,2.],[4.,5.]]
    cfg={'spaces':[dict(type='bedroom',x=0,y=0,w=4,h=4),dict(type='bathroom',x=4,y=.8,w=2.4,h=2.4)],'anchors':{'bed':[1.2,2.],'toilet_zone':[5.2,2.],'sink_zone':[5.2,1.2]}}
    # Synthetic free rectangle with wall strip; fixture test independent of project code.
    free=unary_union([box(.06,.06,3.94,3.94),box(4.06,.86,6.34,3.14),box(3.94,1.5,4.06,2.5)])
    walls=box(0,0,6.4,4).difference(free)
    obs=fixtures(cfg,free);bars=grab_bars(cfg,free,walls,'additional');assert len(bars)==2
    hard=unary_union([o['footprint'] for o in obs+bars])
    f,_,_=floor_features(cfg,free,hard,'large','existing');assert len(f)==2
    f,_,_=floor_features(cfg,free,hard,'matched','removed');assert not f
    print('[PASS] corner clearance, narrow anchor rejection, disconnected route, repeated crossings, fixture placement, bar backing proxy, floor feature states')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--structural',type=Path,default=ROOT);ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--baseline-only',action='store_true');args=ap.parse_args()
    if args.self_test: self_test();return
    root,out=args.structural,args.output
    for d in ('routes','figures'): (out/d).mkdir(parents=True,exist_ok=True)
    grid=get_grid();df=pd.read_csv(root/'candidates.csv');assert df.candidate_id.is_unique
    eligible=df[(df.status=='PASS') & (df.ifc_status=='PASS')].copy()
    if args.baseline_only: eligible=eligible[eligible.baseline.astype(str).str.lower()=='true']
    if eligible.empty: raise ValueError('No eligible E01a candidates')
    route_rows=[];design_rows=[]
    with (out/'candidate_features.jsonl').open('w') as records:
        for row in eligible.itertuples(index=False):
            cid=row.candidate_id; cp=root/'configs'/f'{cid}.yaml';rp=root/'routes'/f'{cid}.json'
            cfg=yaml.safe_load(cp.read_text()); data=json.loads(rp.read_text())
            free=shape(data['free']);walls=shape(data['wall_footprint']);old=LineString(data['route']['waypoints'])
            assert free.is_valid and walls.is_valid and free.covers(old)
            start=Point(cfg['anchors']['bed']);goal=Point(cfg['anchors']['toilet_zone'])
            assert start.distance(Point(old.coords[0]))<EPS and goal.distance(Point(old.coords[-1]))<EPS
            source_hash=hashlib.sha256(cp.read_bytes()+rp.read_bytes()).hexdigest()
            empty_status,empty_route,_=clearance_route(free,start,goal,grid)
            for level in BAR_LEVELS:
                rid=f'{cid}_{level}'
                rr=dict(layout=row.layout,structural_id=cid,route_id=rid,X4=level,original_clearance_m=old.distance(free.boundary),empty_route_status=empty_status,empty_route_clearance_m=empty_route.distance(free.boundary) if empty_route is not None else None,source_sha256=source_hash,status='ERROR')
                line=None;objects=[];hard=Polygon();domain=free
                try:
                    objects=fixtures(cfg,free)+grab_bars(cfg,free,walls,level)
                    for a,b in itertools.combinations(objects,2):
                        # A bar can overlap a fixture in plan only if vertical ranges do not overlap.
                        if min(a['z_max_m'],b['z_max_m'])>max(a['z_min_m'],b['z_min_m']) and a['footprint'].intersection(b['footprint']).area>EPS:
                            raise ValueError('3D proxy overlap: '+a['name']+' / '+b['name'])
                    hard=unary_union([o['footprint'] for o in objects]);domain=free.difference(hard)
                    if not domain.is_valid: raise ValueError('Invalid furnished free space')
                    status,line,raw_len=clearance_route(domain,start,goal,grid)
                    rr.update(status=status,bar_count=sum(o['kind']=='grab_bar_proxy' for o in objects),route_length_m=line.length if line is not None else None,grid_route_length_m=raw_len,clearance_m=line.distance(domain.boundary) if line is not None else None)
                    dump(out/'routes'/f'{rid}.json',dict(route_id=rid,source_sha256=source_hash,units='m',status=status,route=mapping(line) if line is not None else None,free=mapping(domain),original_route=mapping(old),objects=[serial(o) for o in objects],radius_m=RADIUS))
                except Exception as e: rr.update(status='ERROR',error=repr(e))
                route_rows.append(rr);print(rid,rr['status'],rr.get('error',''),flush=True)
                for t,r in itertools.product(TRANSITIONS,RUGS):
                    did=f'{rid}_{t}_{r}';dr=dict(layout=row.layout,structural_id=cid,route_id=rid,design_id=did,X4=level,X10=t,X11=r,route_status=rr['status'],status='ROUTE_UNAVAILABLE')
                    record=dict(design_id=did,route_id=rid,source_sha256=source_hash,units='m',status='ROUTE_UNAVAILABLE')
                    if rr['status']=='PASS':
                        try:
                            ff,strip,rugfoot=floor_features(cfg,free,hard,t,r)
                            si=route_intervals(line,strip);ri=route_intervals(line,rugfoot) if r!='removed' else []
                            dr.update(status='PASS',transition_height_m=TRANSITIONS[t],rug_height_m=RUGS[r],transition_crossing_intervals=len(si),rug_crossing_intervals=len(ri),rug_exposure_m=sum(b-a for a,b in ri),transition_exposure_m=sum(b-a for a,b in si),route_length_m=line.length,clearance_m=line.distance(domain.boundary))
                            record.update(status='PASS',floor_features=[serial(o) for o in ff],transition_interface=mapping(strip),transition_intervals_m=si,rug_intervals_m=ri,transition_height_m=TRANSITIONS[t],rug_height_m=RUGS[r],floor_friction='UNKNOWN',grab_bar_compliance='UNKNOWN')
                            if str(row.baseline).lower()=='true' and level=='additional' and t=='large' and r=='existing':
                                plot(out/'figures'/f'{row.layout}.png',free,walls,objects+ff,old,line,row.layout+' — assumed fixtures and floor features')
                        except Exception as e: dr.update(status='FEATURE_ERROR',error=repr(e));record.update(status='FEATURE_ERROR',error=repr(e))
                    design_rows.append(dr);records.write(json.dumps(record,allow_nan=False)+'\n')
    rd=pd.DataFrame(route_rows);dd=pd.DataFrame(design_rows);rd.to_csv(out/'route_verification.csv',index=False);dd.to_csv(out/'candidates.csv',index=False)
    summary=dict(structural_candidates=len(eligible),route_cases=len(rd),route_status=rd.status.value_counts().to_dict(),empty_route_status=rd.empty_route_status.value_counts().to_dict(),floor_fixture_designs=len(dd),design_status=dd.status.value_counts().to_dict(),by_layout={k:v.status.value_counts().to_dict() for k,v in rd.groupby('layout')},radius_m=RADIUS,limitations='Synthetic fixtures and floor heights assumed; bar backing geometric only; no clinical reach/strength/compliance; no installed furniture observations; floor features traversable, not hard barriers; no friction, risk, cost, IFC or Radiance retrofit export yet; ResPlan read-only.')
    dump(out/'summary.json',summary);print(json.dumps(summary,indent=2))
    if (rd.status=='ERROR').any() or (dd.status=='FEATURE_ERROR').any(): raise SystemExit(1)

if __name__=='__main__': main()
