"""E08b.3: fixed-geometry X9/X11 factorial on recovered ResPlan cohort.
Run at project root. All materials/rugs are explicitly hypothetical; no structural
changes, measured thresholds or code-compliance claims. No lighting/hazard replay yet.
"""
import argparse, csv, hashlib, itertools, json, math, sys, tempfile
from collections import Counter
from pathlib import Path
from shapely.geometry import Point, LineString, Polygon, box, shape, mapping
from shapely.ops import unary_union

for p in ('scripts/datasets','experiments/E01'):
    sys.path.insert(0, str(Path.cwd()/p))
from resplan_pilot import grid_route, parts
from e01_material_pilot import intervals, material_design

IN = Path('results/E08/resplan_geometry_recovery/recovery_verification.csv')
OUT = Path('results/E08/resplan_retrofit_pilot')
RADII = (.20,.25,.35)
LEVELS = list(itertools.product(('intermediate','high'),('existing','removed')))
NAMES = {('intermediate','existing'):'B0',('high','existing'):'X9',('intermediate','removed'):'X11',('high','removed'):'X9+X11'}
EPS=1e-7
LIMIT = ('Fixed nominal estimated geometry; unfurnished room-interior anchors, circular footprints, '
         'hypothetical 0.6 m square 12 mm rug and static hard-floor friction 0.30/0.60, not measured properties. '
         'Accepted door annotations are unknown-friction interfaces, threshold heights unknown and not modeled; '
         'other transitions, fixtures, actual lighting and structural alterations not modeled. '
         'No full accessibility compliance, construction feasibility, clinical outcomes or hazard estimates. '
         'Original 50 layouts retained; this is post-hoc geometry transfer and scenario design, not independent clinical validation.')

def need(ok,msg):
    if not ok: raise ValueError(msg)

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def read(p):return json.loads(Path(p).read_text())

def table(p,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def load(row):
    pid=int(row['plan_id']);gp=Path(row['geometry_path']);ip=Path(row['ifc_path']);mp=Path(row['mesh_path'])
    need(digest(gp)==row['geometry_sha256'],'Geometry hash mismatch')
    hashes=json.loads(row['artifact_sha256'])
    for p in (ip,mp):need(digest(p)==hashes[p.name],f'Artifact hash mismatch: {p}')
    data=read(gp); props=data['properties'];need(int(props['plan_id'])==pid and props['units']=='m' and props['scale_multiplier']==1.0,'Geometry metadata mismatch')
    fs=[(f['properties'],shape(f['geometry'])) for f in data['features']]
    need(all(g.is_valid and not g.is_empty for _,g in fs),'Invalid geometry')
    def one(layer,**tags):
        found=[g for p,g in fs if p['layer']==layer and all(p.get(k)==v for k,v in tags.items())]
        need(len(found)==1,f'Expected one {layer} {tags}');return found[0]
    free=one('walkable');line=one('route',resolution='fine');start=one('anchor',name='start');goal=one('anchor',name='goal')
    need(start.distance(Point(line.coords[0]))<EPS and goal.distance(Point(line.coords[-1]))<EPS,'Anchor mismatch')
    need(free.covers(line) and line.distance(free.boundary)>=.20-EPS,'Nominal route invalid')
    need(math.isclose(line.length,float(row['route_length_m']),abs_tol=EPS),'Route length mismatch')
    mesh=read(mp);need(mesh['units']=='m' and mesh['layout']==f'resplan_{pid}','Mesh identity mismatch')
    need(line.equals_exact(LineString(mesh['route']['waypoints']),EPS),'Mesh route mismatch')
    bed=unary_union([g for p,g in fs if p['layer']=='room' and p['category']=='bedroom' and g.covers(start)])
    need(not bed.is_empty,'Start bedroom unavailable')
    doors=unary_union([g for p,g in fs if p['layer']=='door' and p.get('accepted') is True]).intersection(free)
    return dict(pid=pid,free=free,line=line,start=start,goal=goal,bed=bed,doors=doors,geometry_path=str(gp),mesh_path=str(mp),ifc_path=str(ip),source_hashes={str(gp):row['geometry_sha256'],str(ip):hashes[ip.name],str(mp):hashes[mp.name]})

def choose_rug(m):
    # Deterministic fixed placement along original route, never moved per occupant.
    # A room-interior square avoids doorway overlap. No placement is a recorded exclusion.
    line=m['line']
    for k in range(4,16):
        d=k/10
        if d+.3>=line.length:break
        p=line.interpolate(d);g=box(p.x-.3,p.y-.3,p.x+.3,p.y+.3)
        if m['bed'].covers(g) and m['free'].covers(g) and (m['doors'].is_empty or g.distance(m['doors'])>EPS):
            spans=intervals(line,g)
            if spans and all(a>EPS and b<line.length-EPS for a,b in spans):return g
    return None

def route(m,radius):
    free=m['free'];line=m['line'];start=m['start'];goal=m['goal']
    if free.covers(line) and line.distance(free.boundary)>=radius-EPS:
        return 'PASS_RETAINED',line,None
    safe=free.buffer(-(radius+.0001),quad_segs=32)
    if not safe.covers(start) or not safe.covers(goal):return 'NO_ANCHOR_CLEARANCE',None,None
    component=next((p for p in parts(safe) if p.covers(start) and p.covers(goal)),None)
    if component is None:return 'DISCONNECTED',None,None
    status='GRID_NO_PATH'
    for step in (.05,.025):
        coords,status=grid_route(component,start,goal,step)
        if status=='PASS' and coords:
            l=LineString(coords)
            if free.covers(l) and l.distance(free.boundary)>=radius-EPS:return 'PASS_REPLANNED',l,step
            status='SWEEP_FAILED'
    return status,None,None

def partition(line,doors,rug):
    spans={'door_interface':intervals(line,doors),'rug':intervals(line,rug)}
    cuts=sorted({0.,line.length,*[v for pairs in spans.values() for pair in pairs for v in pair]})
    result=[]
    for a,b in zip(cuts,cuts[1:]):
        if b-a<=1e-12:continue
        mid=(a+b)/2
        name='+'.join(sorted(k for k,iv in spans.items() if any(x<=mid<=y for x,y in iv))) or 'hard_floor'
        if result and result[-1]['surface']==name:
            result[-1].update(end_m=b,length_m=b-result[-1]['start_m'])
        else:result.append(dict(start_m=a,end_m=b,length_m=b-a,surface=name))
    need(math.isclose(sum(s['length_m'] for s in result),line.length,abs_tol=EPS),'Incomplete partition')
    return result,spans

def process(m):
    pid=m['pid'];rug=choose_rug(m)
    rr=[];designs=[];records=[]
    for radius in RADII:
        status,line,step=route(m,radius)
        base=dict(plan_id=pid,radius_m=radius,route_status=status,grid_m=step,route_length_m=line.length if line is not None else None,clearance_m=line.distance(m['free'].boundary) if line is not None else None)
        rr.append(base)
        for x9,x11 in LEVELS:
            name=NAMES[x9,x11];cid=f'resplan_{pid}_{name.replace("+","_")}'
            row=dict(**base,candidate_id=cid,intervention=name,X9=x9,X11=x11,status='NOT_EVALUATED_ROUTE')
            if line is None:designs.append(row);continue
            if rug is None:
                row['status']='NOT_EVALUATED_RUG_PLACEMENT';designs.append(row);continue
            g=rug if x11=='existing' else Polygon()
            seg,spans=partition(line,m['doors'],g)
            mat=material_design(cid,seg,x9,'standard')
            features=[] if g.is_empty else [dict(name='rug_proxy',kind='rug',footprint=mapping(g),z_min_m=0.,z_max_m=.012)]
            row.update(status='PASS',rug_area_m2=g.area,rug_route_m=sum(b-a for a,b in spans['rug']),hard_floor_fraction=mat['hard_floor_fraction'],hard_floor_static_mu=mat['hard_floor_static_mu'],door_interface_route_m=sum(b-a for a,b in spans['door_interface']))
            designs.append(row)
            records.append(dict(**row,units='m',layout=f'resplan_{pid}',route=mapping(line),free=mapping(m['free']),door_interface=mapping(m['doors']),rug_proxy=mapping(g),floor_features=features,surface_segments=seg,material=mat,source_hashes=m['source_hashes'],geometry_path=m['geometry_path'],mesh_path=m['mesh_path'],ifc_path=m['ifc_path'],rug_intervals_m=spans['rug'],door_intervals_m=spans['door_interface'],door_threshold_height='UNKNOWN_NOT_MODELED',full_compliance='UNKNOWN',limitations=LIMIT))
    return dict(plan_id=pid,route_rows=rr,design_rows=designs,records=records,rug_placement='PASS' if rug is not None else 'UNAVAILABLE')

def excluded(pid,status,error):
    rr=[dict(plan_id=pid,radius_m=r,route_status=status) for r in RADII]
    ds=[dict(**a,candidate_id=f'resplan_{pid}_{NAMES[x9,x11].replace("+","_")}',intervention=NAMES[x9,x11],X9=x9,X11=x11,status=status) for a in rr for x9,x11 in LEVELS]
    return dict(plan_id=pid,route_rows=rr,design_rows=ds,records=[],rug_placement='NOT_EVALUATED',error=error)

def self_test():
    f=box(0,0,6,3);line=LineString([(1,1.5),(5,1.5)])
    m=dict(pid=1,free=f,line=line,start=Point(1,1.5),goal=Point(5,1.5),bed=box(0,0,3,3),doors=box(3,1,3.2,2),source_hashes={},geometry_path='test',mesh_path='test',ifc_path='test')
    q=process(m);need(len(q['records'])==12,'Factorial test');need(all(r['status']=='PASS' for r in q['design_rows']),'Design status')
    for r in RADII:
        x={a['intervention']:a for a in q['records'] if a['radius_m']==r}
        need(x['B0']['route']==x['X9+X11']['route'],'Geometry changed')
        need(x['B0']['surface_segments']==x['X9']['surface_segments'],'Friction changed route partition')
        need(x['X11']['rug_route_m']==0 and x['B0']['rug_route_m']>0,'Rug removal failure')
        need(x['X9']['hard_floor_static_mu']==.60 and x['B0']['hard_floor_static_mu']==.30,'Friction levels')
    need(len(excluded(2,'EXCLUDED','test')['design_rows'])==12,'Exclusion coverage')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'checkpoint.json';write(p,q);need(read(p)['plan_id']==1,'Checkpoint')
    print('PASS: 2x2 factorial, three radii, fixed geometry, partition, rug removal, exclusions, checkpoint')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--input',type=Path,default=IN);ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--limit',type=int);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    if a.self_test:self_test();return
    with a.input.open() as f:rows=list(csv.DictReader(f))
    need(len(rows)==50 and len({r['plan_id'] for r in rows})==50,'Expected fixed 50-plan cohort')
    if a.limit is not None:need(1<=a.limit<=50,'Invalid limit');rows=rows[:a.limit]
    manifest=dict(input=str(a.input),input_sha256=digest(a.input),code_sha256=digest(Path(__file__)),grid_code_sha256=digest(Path(sys.modules['resplan_pilot'].__file__)),material_code_sha256=digest(Path(sys.modules['e01_material_pilot'].__file__)),ids=[int(r['plan_id']) for r in rows],radii=RADII,levels=LEVELS,limitations=LIMIT)
    # JSON normalization makes tuple/list representation stable for resume.
    manifest=json.loads(json.dumps(manifest));a.output.mkdir(parents=True,exist_ok=True);mf=a.output/'manifest.json'
    if mf.exists():need(a.resume and read(mf)==manifest,'Existing output: use --resume with identical inputs or a new output path')
    else:need(not a.resume,'No manifest to resume');write(mf,manifest)
    allq=[]
    for row in rows:
        pid=int(row['plan_id']);p=a.output/'checkpoints'/f'{pid}.json'
        if p.exists():
            q=read(p);need(q['plan_id']==pid,'Checkpoint ID mismatch')
            # Recheck the actual source artifacts before trusting a successful checkpoint.
            if row['status']=='PASS':
                for src,expected in [(row['geometry_path'],row['geometry_sha256']),*((row[k],json.loads(row['artifact_sha256'])[Path(row[k]).name]) for k in ('ifc_path','mesh_path'))]:need(digest(src)==expected,'Checkpoint source changed')
        elif row['status']!='PASS':q=excluded(pid,'EXCLUDED_IFC',row.get('error',''));write(p,q)
        else:
            try:q=process(load(row))
            except Exception as e:q=excluded(pid,'PROCESS_ERROR',repr(e))
            write(p,q)
        need(len(q['route_rows'])==3 and len(q['design_rows'])==12,'Checkpoint coverage mismatch');allq.append(q)
        print(pid,q['rug_placement'],Counter(r['status'] for r in q['design_rows']),q.get('error',''),flush=True)
    rr=[r for q in allq for r in q['route_rows']];ds=[r for q in allq for r in q['design_rows']];recs=[r for q in allq for r in q['records']]
    table(a.output/'route_verification.csv',rr);table(a.output/'candidate_verification.csv',ds)
    with (a.output/'candidate_routes.jsonl').open('w') as f:
        for r in recs:f.write(json.dumps(r,allow_nan=False)+'\n')
    summary=dict(selected_plans=len(rows),ifc_passed=sum(r['status']=='PASS' for r in rows),rug_placements=dict(Counter(q['rug_placement'] for q in allq)),route_requests=len(rr),route_status=dict(Counter(r['route_status'] for r in rr)),candidate_route_requests=len(ds),candidate_route_status=dict(Counter(r['status'] for r in ds)),unique_passed_candidates=len({r['candidate_id'] for r in recs}),passed_candidate_routes=len(recs),limitations=LIMIT)
    write(a.output/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    if any(r['status']=='PROCESS_ERROR' for r in ds):raise SystemExit(1)

if __name__=='__main__':main()
