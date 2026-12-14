#!/usr/bin/env python3
"""E14 representative frozen-route Radiance cross-check. Run from either project root.
Same provisional geometry, source flux and sensor positions as E11; no clinical or
field photometry validation. Synthetic diffuse materials and isotropic spherical lights.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import shape, box, Point
from shapely.ops import unary_union
from shapely import constrained_delaunay_triangles

E11=Path('results/E11/furnished_retrofit')
DEC=Path('results/E14/budget_lifecycle/replay/decisions_replay.csv.gz')
OUT=Path('results/E14/radiance_verification')
RAD={'older_comfortable':.2,'older_slow':.2,'low_clearance_scenario':.2,'reduced_vision_scenario':.2,'reduced_balance_scenario':.2,'cane_scenario':.25,'walker_scenario':.35}
H=2.5; Z=.03; R=.02
LIMIT='Representative numerical cross-check only, not measured illuminance. E11 provisional walls and object footprints, isotropic source approximated with luminous sphere, assumed diffuse reflectance and ceiling, no rug/threshold optical changes (same omission as E11), no glare or clinical validation. No flux retargeting. Selection frozen before tracing; failures retained. No change to frozen economic selections.'
def need(x,m):
    if not x: raise ValueError(m)
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def poly_parts(g):
    if g.is_empty:return []
    if g.geom_type=='Polygon':return [g]
    return [p for q in getattr(g,'geoms',[]) for p in poly_parts(q)]
def triangles(p):
    t=poly_parts(constrained_delaunay_triangles(p));need(abs(sum(x.area for x in t)-p.area)<1e-7*max(1,p.area),'triangulation area mismatch');return t
def faces(g,lo,hi):
    for p in poly_parts(g):
        need(p.is_valid,'invalid polygon')
        for tri in triangles(p):
            xy=list(tri.exterior.coords)[:-1]
            yield [(x,y,lo) for x,y in reversed(xy)]
            yield [(x,y,hi) for x,y in xy]
        for ring in [p.exterior,*p.interiors]:
            xy=list(ring.coords)
            for (x,y),(u,v) in zip(xy[:-1],xy[1:]):
                if (x,y)!=(u,v):yield [(x,y,lo),(u,v,lo),(u,v,hi),(x,y,hi)]
def mat(n,rho):return f'void plastic {n}\n0\n0\n5 {rho} {rho} {rho} 0 0\n'
def polygon(n,m,pts):
    return f'{m} polygon {n}\n0\n0\n{3*len(pts)} '+' '.join(f'{v:.10g}' for p in pts for v in p)+'\n'
def source(x,y,flux,i):
    # Luminous sphere: radiant exitance pi*L, surface 4*pi*r^2, 179 lm/W.
    L=flux/(4*math.pi**2*R**2*179)
    return f'void light emit_{i}\n0\n0\n3 {L:.12g} {L:.12g} {L:.12g}\nemit_{i} sphere lamp_{i}\n0\n0\n4 {x:.10g} {y:.10g} {H} {R}\n'
def geometry(g,xy,reflective):
    floors=unary_union([shape(r['polygon']) for r in g['rooms']]);bare=shape(g['bare']);wall=floors.difference(bare)
    solids=[(wall,0.,2.7,'wall')]+[(shape(o['footprint']),max(0.,o['zmin_m']),o['zmax_m'],'furniture') for o in g['objects'] if o['zmax_m']>.03 and o['zmax_m']>max(0.,o['zmin_m'])]
    for x,y in xy:
        q=Point(x,y);need(floors.covers(q.buffer(R)),'source outside floor')
        need(not any(lo-R<=H<=hi+R and p.distance(q)<=R for p,lo,hi,_ in solids),'source intersects obstacle')
    rho={'wall':.5,'furniture':.3,'floor':.25,'ceiling':.7} if reflective else dict.fromkeys(['wall','furniture','floor','ceiling'],0.)
    text=''.join(mat(k,v) for k,v in rho.items());i=0
    for p,lo,hi,m in solids:
        for pts in faces(p,lo,hi):text+=polygon(f'p{i}',m,pts);i+=1
    for p in poly_parts(floors):
        for tri in triangles(p):
            xy2=list(tri.exterior.coords)[:-1]
            for z,m in [(0.,'floor'),(2.7,'ceiling')]:
                text+=polygon(f'p{i}',m,[(x,y,z) for x,y in xy2]);i+=1
    return text

def trace(text,path,pts,ab,pr,engine):
    path=path.with_suffix('.rad');path.write_text(text);octree=path.with_suffix('.oct');octree.write_bytes(pr.oconv(str(path),frozen=True));v=np.asarray(engine.trace_illuminance(octree,pts,ambient_bounces=ab),float).reshape(-1);need(v.shape==(len(pts),) and np.isfinite(v).all() and (v>=0).all(),'invalid trace');return v

def mean(d,v): return float(np.trapezoid(v,d)/d[-1])
def selftest(out=None):
    p=box(0,0,4,4).difference(box(1,1,2,2));need(len(list(faces(p,0,1)))>0,'faces');need(abs(sum(t.area for t in triangles(p))-15)<1e-10,'hole area');print('[PASS] geometry and hole triangulation')
    if out is not None:
        import pyradiance as pr
        from saferetrofit.lighting import engine
        out.mkdir(parents=True,exist_ok=True);pts=np.array([[0.,0.,Z],[1.,0.,Z],[2.,0.,Z]]);f=100.;v=trace(source(0,0,f,0),out/'isotropic',pts,0,pr,engine);expected=f*(H-Z)/(4*math.pi*((H-Z)**2+pts[:,0]**2)**1.5);err=float(np.max(abs(v/expected-1)));print('Isotropic relative error:',err);need(err<=.05,'Radiance sphere flux check failed')

def run(out,n,seed):
    import pyradiance as pr
    from saferetrofit.lighting import engine
    need(not out.exists() or not any(out.iterdir()),'output not empty; preserve it');out.mkdir(parents=True,exist_ok=True);selftest(out/'selftest')
    d=pd.read_csv(DEC);d=d[(d.weighting=='equal_families')&(d.budget_usd==1000)&(d.policy.isin(['nominal','lifecycle_mean']))];keys=['house_index','bed_id','toilet_id','profile'];need(not d.duplicated(keys+['policy']).any(),'duplicate decisions')
    rng=np.random.default_rng(seed);houses=sorted(d.house_index.unique());houses=sorted(rng.choice(houses,min(n,len(houses)),replace=False).tolist());requests=[]
    for house in houses:
        z=d[d.house_index==house];contexts=z[keys].drop_duplicates().sort_values(keys).reset_index(drop=True);ctx=contexts.iloc[int(rng.integers(len(contexts)))];g=z.merge(pd.DataFrame([ctx]),on=keys);need(len(g)==2,'incomplete context');a=g.iloc[0];r=RAD[a.profile]
        requests.append(dict(house_index=int(house),bed_id=a.bed_id,toilet_id=a.toilet_id,profile=a.profile,radius_m=r,role='baseline',candidate_id=a.baseline_id))
        for row in g.itertuples():requests.append(dict(house_index=int(house),bed_id=row.bed_id,toilet_id=row.toilet_id,profile=row.profile,radius_m=r,role=row.policy,candidate_id=row.candidate_id))
        requests.append(dict(house_index=int(house),bed_id=a.bed_id,toilet_id=a.toilet_id,profile=a.profile,radius_m=r,role='lighting_20lux_control',candidate_id=None))
    # Resolve selected records and single-X5 controls before tracing. No replacements.
    rec={};controls={};base={};wanted={(x['candidate_id'],x['radius_m']) for x in requests if x['candidate_id'] is not None};ctxwanted={(x['house_index'],x['bed_id'],x['toilet_id'],x['radius_m']) for x in requests}
    with (E11/'candidates.jsonl').open() as f:
        for line in f:
            r=json.loads(line);k=(r['candidate_id'],r['radius_m']);ctx=(r['house_index'],r['bed_id'],r['toilet_id'],r['radius_m']);
            if k in wanted:need(k not in rec,'duplicate record');rec[k]=r
            if ctx in ctxwanted and r['baseline']:base[ctx]=r
            if ctx in ctxwanted and r['X5']==20.:controls.setdefault(ctx,[]).append(r)
    need(set(rec)==wanted,'missing frozen records');
    for x in requests:
        if x['candidate_id'] is not None:continue
        ctx=(x['house_index'],x['bed_id'],x['toilet_id'],x['radius_m']);b=base[ctx];c=[r for r in controls.get(ctx,[]) if all(r[f'X{i}']==b[f'X{i}'] for i in range(1,13) if i!=5)];need(len(c)<=1,'duplicate control');
        if c:x['candidate_id']=c[0]['candidate_id'];rec[(x['candidate_id'],x['radius_m'])]=c[0]
    dump(out/'manifest.json',dict(seed=seed,requests=requests,inputs={str(p):sha(p) for p in [DEC,E11/'candidates.jsonl',Path(__file__)]},limitations=LIMIT));rows=[];cache={}
    for x in requests:
        k=(x['candidate_id'],x['radius_m']);row=dict(x)
        try:
            need(k in rec,'lighting control unavailable');r=rec[k];p=read(r['lighting']['profile']);g=read(r['geometry_path']);d0=np.array(p['distance_m']);xy=np.array(p['xy']);sources=np.array(p['source_xy']);flux=r['lighting']['flux_per_source_lm'];ref=np.array(p['lux_per_lumen_per_source'])*flux;pts=np.column_stack([xy,np.full(len(xy),Z)]);need(abs(mean(d0,ref)-r['lighting']['active_mean_lux'])<1e-6,'profile mismatch');folder=out/f"{r['candidate_id']}_r{int(r['radius_m']*100)}";folder.mkdir(exist_ok=True)
            if k not in cache:
                lights=''.join(source(a,b,flux,i) for i,(a,b) in enumerate(sources));direct=trace(geometry(g,sources,False)+lights,folder/'direct',pts,0,pr,engine);total=trace(geometry(g,sources,True)+lights,folder/'diffuse',pts,2,pr,engine);dm=mean(d0,direct);rm=mean(d0,ref);tm=mean(d0,total);need(rm>0,'zero reference mean');nmae=mean(d0,np.abs(direct-ref))/rm;pd.DataFrame(dict(distance_m=d0,x_m=xy[:,0],y_m=xy[:,1],e11_lux=ref,radiance_direct_lux=direct,radiance_diffuse_lux=total)).to_csv(folder/'profile.csv',index=False);cache[k]=dict(status='PASS',target_lux=r['X5'],e11_mean_lux=rm,radiance_direct_mean_lux=dm,radiance_diffuse_mean_lux=tm,relative_mean_difference=(dm-rm)/rm,normalized_mae=nmae,within_10pct_nmae=bool(nmae<=.10),diffuse_to_direct_ratio=tm/dm if dm>0 else None,profile_sha256=sha(r['lighting']['profile']),geometry_sha256=sha(r['geometry_path']))
            row.update(cache[k])
        except Exception as e:row.update(status='FAILED',error=repr(e))
        rows.append(row);print(x['house_index'],x['role'],row['status'],row.get('error',''),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'verification.csv',index=False);p=df[df.status=='PASS'];summary=dict(requests=len(df),houses=len(houses),passed=len(p),failed=len(df)-len(p),unique_passed=len(cache),within_10pct_nmae=int(p.within_10pct_nmae.sum()) if len(p) else 0,median_nmae=float(p.normalized_mae.median()) if len(p) else None,limitations=LIMIT);dump(out/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,default=OUT);a.add_argument('--houses',type=int,default=12);a.add_argument('--seed',type=int,default=2048);a.add_argument('--self-test',action='store_true');a.add_argument('--radiance-self-test',action='store_true');v=a.parse_args()
    if v.self_test:selftest()
    elif v.radiance_self_test:selftest(v.output)
    else:run(v.output,v.houses,v.seed)
