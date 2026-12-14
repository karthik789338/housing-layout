#!/usr/bin/env python3
"""Inventory ProcTHOR training geometry, not a collision or accessibility model."""
import argparse, csv, gzip, hashlib, json, random, math
from collections import Counter
from pathlib import Path
from shapely.geometry import Polygon
from shapely.ops import unary_union

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def dump(p,d): p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def write(p,rows,fields):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def objects(seq):
    for o in seq:
        yield o
        yield from objects(o.get('children') or [])
def inspect(h,i):
    rooms=h['rooms']; ids=[r['id'] for r in rooms]
    if len(set(ids))!=len(ids) or not ids: raise ValueError('invalid room IDs')
    polys=[]; types=Counter(); levels=[]
    for r in rooms:
        v=r['floorPolygon']; p=Polygon([(float(q['x']),float(q['z'])) for q in v]); y=[float(q['y']) for q in v]
        if not p.is_valid or p.area<=0 or not math.isfinite(p.area) or not all(math.isfinite(a) for a in y): raise ValueError('invalid room polygon')
        if max(y)-min(y)>1e-5: raise ValueError('nonplanar floor')
        levels.append(y[0]); polys.append(p);types[r.get('roomType','UNKNOWN')]+=1
    if max(levels)-min(levels)>1e-5: raise ValueError('multiple floor elevations')
    u=unary_union(polys); overlap=sum(p.area for p in polys)-u.area
    if overlap>1e-5: raise ValueError('overlapping rooms')
    obs=list(objects(h.get('objects',[]))); assets=Counter(str(o.get('assetId','UNKNOWN')) for o in obs)
    # Topology only: an annotated door is not proof of a traversable opening.
    adj={r:set() for r in ids}; interior=0
    for d in h.get('doors',[]):
        a,b=d.get('room0'),d.get('room1')
        if a in adj and b in adj and a!=b: adj[a].add(b);adj[b].add(a);interior+=1
    beds=[r['id'] for r in rooms if r.get('roomType','').lower()=='bedroom']; baths={r['id'] for r in rooms if r.get('roomType','').lower()=='bathroom'}
    hops=[]
    for b in beds:
        seen={b}; frontier={b}; n=0
        while frontier and not frontier&baths:
            frontier=set().union(*(adj[x] for x in frontier))-seen;seen|=frontier;n+=1
        if frontier&baths: hops.append(n)
    status='ELIGIBLE_TOPOLOGY' if hops else 'NO_ANNOTATED_BED_BATH_PATH'
    tier='1-3' if len(rooms)<=3 else '4-6' if len(rooms)<=6 else '7+'
    return dict(house_index=i,status=status,rooms=len(rooms),bedrooms=len(beds),bathrooms=len(baths),floor_area_m2=u.area,objects=len(obs),unique_assets=len(assets),interior_doors=interior,min_room_hops=min(hops) if hops else '',complexity=tier,schema=str(h.get('metadata',{}).get('schema','UNKNOWN')),error=''),assets,types
FIELDS=['house_index','status','rooms','bedrooms','bathrooms','floor_area_m2','objects','unique_assets','interior_doors','min_room_hops','complexity','schema','error']
def run(root,out,n,seed):
    if out.exists() and any(out.iterdir()): raise ValueError('output directory not empty')
    out.mkdir(parents=True,exist_ok=True); p=root/'train.jsonl.gz';digest=sha(p)
    expected=(root/'SHA256SUMS').read_text().split()[0]; assert digest==expected,'archive hash mismatch'
    rev=(root/'source_revision.txt').read_text().strip(); rows=[];assets=Counter();types=Counter()
    with gzip.open(p,'rt') as f:
        for i,line in enumerate(f):
            try:
                r,a,t=inspect(json.loads(line),i);rows.append(r);assets.update(a);types.update(t)
            except (ValueError,TypeError,KeyError,AttributeError) as e: rows.append(dict(house_index=i,status='REJECTED',error=str(e)))
    eligible=[r for r in rows if r['status']=='ELIGIBLE_TOPOLOGY']; rng=random.Random(seed); selected=[]
    for tier in ['1-3','4-6','7+']:
        pool=[r for r in eligible if r['complexity']==tier];selected+=rng.sample(pool,min(n,len(pool)))
    wanted={r['house_index'] for r in selected}; pa=Counter(); examples={}
    with gzip.open(p,'rt') as f,(out/'pilot_houses.jsonl').open('w') as g:
        for i,line in enumerate(f):
            if i not in wanted: continue
            h=json.loads(line);g.write(json.dumps({'house_index':i,'house':h},separators=(',',':'))+'\n');pa.update(str(o.get('assetId','UNKNOWN')) for o in objects(h.get('objects',[])))
            if len(examples)<3:
                examples[str(i)]={k:(h[k][0] if isinstance(h[k],list) and h[k] else h[k]) for k in ('rooms','doors','walls','objects','metadata') if k in h}
    write(out/'inventory.csv',rows,FIELDS);write(out/'pilot_selection.csv',selected,FIELDS)
    write(out/'pilot_asset_ids.csv',[{'asset_id':k,'count':v} for k,v in pa.most_common()],['asset_id','count'])
    dump(out/'schema_examples.json',examples)
    s={'training_records':len(rows),'status':dict(Counter(r['status'] for r in rows)),'eligible_complexity':dict(Counter(r['complexity'] for r in eligible)),'pilot_complexity':dict(Counter(r['complexity'] for r in selected)),'pilot_houses':len(selected),'pilot_unique_assets':len(pa),'room_types':dict(types),'seed':seed,'source_revision':rev,'archive_sha256':digest,'limitations':'Room geometry and annotated door graph only. No furniture footprint, actual clearance, code compliance, route feasibility, asset bounds or duplicate-cluster validation yet. Train-only development pilot; room count is a coarse complexity proxy.'}
    dump(out/'summary.json',s);print(json.dumps(s,indent=2))
def self_test():
    def room(id,t,x): return {'id':id,'roomType':t,'floorPolygon':[{'x':a,'y':0,'z':b} for a,b in [(x,0),(x+2,0),(x+2,2),(x,2)]]}
    h={'rooms':[room('a','Bedroom',0),room('b','Bathroom',2)],'doors':[{'room0':'a','room1':'b'}],'objects':[{'assetId':'bed','children':[{'assetId':'pillow'}]}]}
    r,a,t=inspect(h,0); assert r['floor_area_m2']==8 and r['min_room_hops']==1 and sum(a.values())==2
    h['doors']=[];assert inspect(h,0)[0]['status']=='NO_ANNOTATED_BED_BATH_PATH';print('[PASS] geometry, nested objects, annotated room graph and disconnected control')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/external/ProcTHOR'));p.add_argument('--output',type=Path,default=Path('results/E09/procthor_inventory'));p.add_argument('--per-tier',type=int,default=10);p.add_argument('--seed',type=int,default=2033);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else run(a.root,a.output,a.per_tier,a.seed)
