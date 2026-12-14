"""E04b: scenario-based lateral placement and recovery-capacity exceedance.
Not a fall probability, musculoskeletal simulation, or validated recovery model.
Uses verified E04a step records and E02b route geometry. Run from project root.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import shapely as sh
from shapely.geometry import LineString, box, shape
from shapely.ops import nearest_points

ROOT=Path('results/E04/mechanism_pilot')
ROUTES=Path('results/E02/route_pilot')
OUT=Path('results/E04/recovery_pilot')
EPS=1e-7
PARAMS=dict(lateral_sd_m=.03,friction_scale=.10,edge_scale_mm=10.,lateral_scale_m=.05,
            reference_capacity_mean=1.,reduced_capacity_mean=.60,capacity_cv=.25,
            support_reach_m=.60,support_capacity_bonus=.25)
# name, lateral SD multiplier, capacity multiplier, support bonus, unknown friction assumption
SCENARIOS=[('nominal',1.,1.,0.,None),('no_lateral_error',0.,1.,0.,None),
 ('lateral_half',.5,1.,0.,None),('lateral_double',2.,1.,0.,None),
 ('capacity_half',1.,.5,0.,None),('capacity_150pct',1.,1.5,0.,None),
 ('potential_bar_support',1.,1.,.25,None),('unknown_mu_015',1.,1.,0.,.15),
 ('unknown_mu_030',1.,1.,0.,.30),('unknown_mu_060',1.,1.,0.,.60)]
LIMITS=('Uncalibrated dimensionless demand/capacity model; friction, edge and lateral deficits are proxies. '
 'Lateral displacement is independent Gaussian at step endpoints, not observed missteps or continuous collision trajectories. '
 'Max combines normalized mechanism demands without assuming additive severity. Unknown friction bounded by zero deficit and zero available coefficient. '
 'Grab-bar proximity with unobstructed planar segment is an optimistic support opportunity only; nominal support bonus zero. '
 'No actual reach, grip, structural capacity, dynamics, compensatory stepping, fatigue, transfers, return, injuries or clinical fall probabilities. '
 'All planned steps replayed even after first modeled exceedance; counts are exposure, not successive falls.')

def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def boolean(s):
    if pd.api.types.is_bool_dtype(s):return s.to_numpy(bool)
    v=s.astype(str).str.lower();need(v.isin(['true','false','0','1']).all(),'Invalid Boolean')
    return v.isin(['true','1']).to_numpy()
def close(x,y,msg):need(np.allclose(x,y,rtol=1e-9,atol=EPS,equal_nan=False),msg)

def load_steps(path,episode_path,summary_row,L):
    f=pd.read_csv(path).sort_values(['replicate','step_index']).reset_index(drop=True)
    ep=pd.read_csv(episode_path).sort_values('replicate').reset_index(drop=True)
    n=int(summary_row.journeys);need(n>0 and len(f)>0 and len(ep)==n,'Missing rows')
    need(np.array_equal(ep.replicate,np.arange(n)),'Invalid episode IDs')
    need(not f.duplicated(['replicate','step_index']).any(),'Duplicate step IDs')
    r=f.replicate.to_numpy(int);k=f.step_index.to_numpy(int)
    need(np.array_equal(f.replicate,r) and np.array_equal(f.step_index,k),'Noninteger IDs')
    need(np.all((r>=0)&(r<n)&(k>=0)),'Invalid step IDs')
    need(np.array_equal(f.groupby('replicate').cumcount(),k),'Noncontiguous steps')
    need(np.array_equal(np.bincount(r,minlength=n),ep.steps),'Step counts mismatch')
    start=f.start_m.to_numpy(float);end=f.end_m.to_numpy(float);t=f.end_time_s.to_numpy(float)
    need(np.isfinite(np.column_stack([start,end,t])).all() and (end>start).all() and (t>0).all(),'Invalid step trajectory')
    close(start[k==0],0.,'Invalid initial position');close(start[k>0],np.roll(end,1)[k>0],'Step discontinuity')
    need((t[k>0]>np.roll(t,1)[k>0]).all(),'Nonincreasing time');close(f.groupby('replicate').end_m.last(),L,'Route endpoint mismatch')
    unknown=boolean(f.friction_unresolved);slip=boolean(f.friction_deficit);trip=boolean(f.clearance_deficit)
    demand=f.friction_demand.to_numpy(float);avail=f.available_mu.to_numpy(float);margin=f.friction_margin.to_numpy(float)
    edge=f.max_clearance_deficit_mm.to_numpy(float)
    need(np.isfinite(demand).all() and (demand>0).all() and np.isfinite(edge).all() and (edge>=0).all(),'Invalid mechanism severity')
    need(np.array_equal(unknown,np.isnan(avail)) and np.array_equal(unknown,np.isnan(margin)),'Unknown data mismatch')
    need(np.isfinite(avail[~unknown]).all() and (avail[~unknown]>0).all(),'Invalid friction coefficient')
    close(margin[~unknown],avail[~unknown]-demand[~unknown],'Friction margin mismatch')
    need(np.array_equal(slip,margin<0) and np.array_equal(trip,edge>0),'Deficit flag mismatch')
    need(np.array_equal(boolean(f.union_deficit_lower),slip|trip) and np.array_equal(boolean(f.union_deficit_upper),slip|trip|unknown),'Union mismatch')
    for col,mask in [('friction_deficit_steps',slip),('clearance_deficit_steps',trip),('unresolved_friction_contacts',unknown),('union_deficit_steps_lower',slip|trip),('union_deficit_steps_upper',slip|trip|unknown)]:
        need(np.array_equal(np.bincount(r,weights=mask,minlength=n),ep[col]),f'E04a regression mismatch: {col}')
    need(len(f)==summary_row.steps and slip.sum()==summary_row.friction_deficit_steps and trip.sum()==summary_row.clearance_deficit_steps,'E04a summary mismatch')
    return f,ep


def geometry(line,free,radius,s,objects):
    need(line.geom_type=='LineString' and line.is_valid and free.is_valid and free.covers(line) and line.distance(free.boundary)+EPS>=radius,'Invalid source route')
    need(np.isfinite(radius) and radius>0,'Invalid radius')
    L=line.length
    points=sh.line_interpolate_point(line,s);xy=sh.get_coordinates(points)
    # Local secant normal; at corners this is an approximation to path direction.
    before=sh.get_coordinates(sh.line_interpolate_point(line,np.maximum(0,s-.01)))
    after=sh.get_coordinates(sh.line_interpolate_point(line,np.minimum(L,s+.01)))
    tang=after-before;norm=np.linalg.norm(tang,axis=1)
    need((norm>1e-10).all(),'Degenerate local direction')
    normal=np.column_stack([-tang[:,1],tang[:,0]])/norm[:,None]
    bars=[shape(o['footprint']) for o in objects if o['kind']=='grab_bar_proxy' and o.get('wall_backing_proxy') is True]
    support=np.zeros(len(s),bool)
    # Candidate planar support opportunity only. Do not require the body to move toward the bar.
    if bars:
        expanded=free.buffer(EPS)
        for bar in bars:
            near=np.flatnonzero(sh.distance(points,bar)<=PARAMS['support_reach_m'])
            for i in near:
                if support[i]:continue
                q=nearest_points(points[i],bar)[1]
                support[i]=expanded.covers(LineString([points[i],q]))
    return xy,normal,support


def lateral_deficit(free,radius,xy,normal,z,scale):
    offset=z*PARAMS['lateral_sd_m']*scale
    p=sh.points(xy+normal*offset[:,None])
    distance=sh.distance(p,free.boundary)
    signed=np.where(sh.covers(free,p),distance,-distance)
    return np.maximum(0.,radius-signed-EPS),offset


def model(f,lat,cap,support,bonus=0.,unknown_mu=None):
    demand=f.friction_demand.to_numpy(float);unknown=boolean(f.friction_unresolved)
    known=np.maximum(0.,-f.friction_margin.fillna(0.).to_numpy(float))
    if unknown_mu is None:
        slip_lo=known;slip_hi=np.where(unknown,demand,known)
    else:
        slip_lo=np.where(unknown,np.maximum(0.,demand-unknown_mu),known);slip_hi=slip_lo
    edge=f.max_clearance_deficit_mm.to_numpy(float)
    trip=edge/PARAMS['edge_scale_mm'];side=lat/PARAMS['lateral_scale_m']
    lo=np.maximum.reduce([slip_lo/PARAMS['friction_scale'],trip,side]);hi=np.maximum.reduce([slip_hi/PARAMS['friction_scale'],trip,side])
    capacity=cap+bonus*support
    need(np.isfinite(capacity).all() and (capacity>0).all() and np.isfinite(hi).all() and (hi>=lo).all(),'Invalid capacity/bounds')
    return dict(slip_deficit_lower=slip_lo,slip_deficit_upper=slip_hi,lateral_deficit_m=lat,capacity=capacity,demand_lower=lo,demand_upper=hi,excess_lower=np.maximum(0.,lo-capacity),excess_upper=np.maximum(0.,hi-capacity))


def episodes(f,m,n):
    r=f.replicate.to_numpy(int);k=f.step_index.to_numpy(int)
    result=pd.DataFrame({'replicate':np.arange(n)})
    result['lateral_violation_steps']=np.bincount(r,weights=m['lateral_deficit_m']>0,minlength=n).astype(int)
    for bound in ['lower','upper']:
        x=m['excess_'+bound];mask=x>0
        result['exceedance_steps_'+bound]=np.bincount(r,weights=mask,minlength=n).astype(int)
        result['sum_excess_'+bound]=np.bincount(r,weights=x,minlength=n)
        first=np.full(n,np.iinfo(np.int64).max,dtype=np.int64);np.minimum.at(first,r[mask],k[mask])
        result['first_exceedance_step_'+bound]=np.where(first==np.iinfo(np.int64).max,-1,first)
    need((result.exceedance_steps_lower<=result.exceedance_steps_upper).all(),'Reversed count bounds')
    need((result.sum_excess_lower<=result.sum_excess_upper+EPS).all(),'Reversed severity bounds')
    return result


def summarize(ep,m,support):
    result=dict(journeys=len(ep),steps=len(m['capacity']),potential_support_steps=int(support.sum()),lateral_violation_steps=int(ep.lateral_violation_steps.sum()),mean_lateral_violation_steps=float(ep.lateral_violation_steps.mean()))
    for b in ['lower','upper']:
        x=ep['exceedance_steps_'+b]
        result['mean_exceedance_steps_'+b]=float(x.mean());result['any_exceedance_'+b]=float((x>0).mean());result['mean_sum_excess_'+b]=float(ep['sum_excess_'+b].mean())
    return result


def random_fields(seed,layout,r,k,max_steps):
    need((k<max_steps).all(),'Step cap too small')
    # Per-layout common random numbers across profiles and designs; independent streams.
    key=int.from_bytes(hashlib.sha256(f'E04b:{seed}:{layout}'.encode()).digest()[:8],'little')
    streams=np.random.SeedSequence(key).spawn(2)
    # Allocate up to fixed max_steps per journey; all 1000-replicate pairs share alignment.
    return tuple(np.random.default_rng(s).standard_normal((int(r.max())+1,max_steps))[r,k] for s in streams)


def evaluate(f,c,p,seed,max_steps):
    n=int(f.replicate.max())+1;r=f.replicate.to_numpy(int);k=f.step_index.to_numpy(int)
    line=shape(c['route']);free=shape(c['free']);radius=float(p['radius_m'])
    close(radius,c['radius_m'],'Profile radius mismatch')
    xy,normal,support=geometry(line,free,radius,f.end_m.to_numpy(float),c['objects'])
    zlat,zcap=random_fields(seed,c['layout'],r,k,max_steps)
    balance=p['balance'];need(balance in ['reference','reduced'],'Invalid balance class')
    cv=PARAMS['capacity_cv'];variance=np.log1p(cv*cv)
    mean=PARAMS[balance+'_capacity_mean'];basecap=np.exp(np.log(mean)-variance/2+np.sqrt(variance)*zcap)
    cache={};results={};nom=None;latcache={}
    for name,ls,cs,bonus,mu in SCENARIOS:
        if ls not in latcache:latcache[ls]=lateral_deficit(free,radius,xy,normal,zlat,ls)
        lat,offset=latcache[ls];m=model(f,lat,basecap*cs,support,bonus,mu);ep=episodes(f,m,n)
        results[name]=summarize(ep,m,support);cache[name]=ep
        if name=='nominal':nom=(ep,m,offset,support)
    def le(a,b):
        for bound in ['lower','upper']:
            for metric in ['exceedance_steps_','sum_excess_']:
                need((cache[a][metric+bound]<=cache[b][metric+bound]+EPS).all(),f'Monotonicity {a} vs {b}')
    le('capacity_150pct','nominal');le('nominal','capacity_half');le('potential_bar_support','nominal');le('no_lateral_error','nominal')
    le('unknown_mu_060','unknown_mu_030');le('unknown_mu_030','unknown_mu_015')
    # No monotonic assumption for larger lateral offsets in arbitrary nonconvex geometry.
    for name in ['unknown_mu_015','unknown_mu_030','unknown_mu_060']:
        for metric in ['exceedance_steps_','sum_excess_']:
            q=cache[name][metric+'lower'];need((q>=cache['nominal'][metric+'lower']-EPS).all() and (q<=cache['nominal'][metric+'upper']+EPS).all(),'Unknown friction outside nominal bounds')
    need((latcache[0.][0]==0).all(),'Zero-offset route violates footprint')
    return nom,results


def self_test():
    line=LineString([(0,0),(2,0)]);free=box(-1,-.3,3,.3);s=np.array([.5,1.])
    xy,normal,support=geometry(line,free,.2,s,[])
    lat,_=lateral_deficit(free,.2,xy,normal,np.array([0.,5.]),1.)
    close(lat,[0.,.05-EPS],'Lateral deficit test')
    f=pd.DataFrame(dict(replicate=[0,0],step_index=[0,1],friction_demand=[.3,.25],friction_margin=[-.1,np.nan],friction_unresolved=[False,True],max_clearance_deficit_mm=[5.,0.]))
    m=model(f,lat,np.array([.6,.6]),support);close(m['demand_lower'],[1.,(.05-EPS)/.05],'Max union');close(m['demand_upper'],[1.,2.5],'Unknown bound')
    ep=episodes(f,m,1);need(ep.exceedance_steps_lower.iloc[0]==2 and ep.first_exceedance_step_upper.iloc[0]==0,'Episode reduction')
    z=model(f,np.zeros(2),np.full(2,100.),support);need(not (z['excess_upper']>0).any(),'High capacity control')
    f0=f.assign(friction_margin=[.1,.1],friction_unresolved=False,max_clearance_deficit_mm=0.);z=model(f0,np.zeros(2),np.ones(2),support);need(not z['excess_upper'].any(),'Zero deficit control')
    # end-to-end evaluate with mock route and actual schema
    c=dict(route=sh.geometry.mapping(line),free=sh.geometry.mapping(free),radius_m=.2,layout='test',objects=[])
    f['end_m']=s;nom,res=evaluate(f,c,dict(radius_m=.2,balance='reference'),2026,16);need(len(res)==10,'Scenario count')
    n2,r2=evaluate(f,c,dict(radius_m=.2,balance='reduced'),2026,16);need(np.all(n2[1]['excess_lower']>=nom[1]['excess_lower']),'Reduced capacity control')
    bar=box(.8,.25,1.2,.30);domain=free.difference(bar)
    _,_,sup=geometry(line,domain,.2,s,[dict(kind='grab_bar_proxy',wall_backing_proxy=True,footprint=sh.geometry.mapping(bar))]);need(sup.all(),'Support opportunity test')
    print('[PASS] lateral geometry, max-demand overlap, unknown bounds, first exceedance, zero deficit, high capacity, ten scenarios, reduced capacity, support opportunity')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--input',type=Path,default=ROOT);ap.add_argument('--route-input',type=Path,default=ROUTES);ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--layout',choices=list('ABCD'));ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--max-steps',type=int,default=256);a=ap.parse_args()
    if a.self_test:self_test();return
    rr,root,out=a.route_input,a.input,a.output
    need(a.max_steps>0,'Invalid step cap')
    need(out.resolve() not in [root.resolve(),rr.resolve()],'Output must not overwrite input')
    ms=json.loads((root/'summary.json').read_text());rs=json.loads((rr/'summary.json').read_text())
    need(set(ms['status'])=={'PASS'} and ms['failed_controls']==0 and ms['seed']==rs['seed']==a.seed,'Unverified or mismatched source')
    table=pd.read_csv(root/'mechanism_summary.csv');need(not table.duplicated(['candidate_id','profile']).any() and (table.status=='PASS').all(),'Invalid mechanism summary')
    need(len(table)==ms['requested_pairs'] and table.journeys.sum()==ms['journeys'],'Summary totals mismatch')
    if a.layout:table=table[table.layout.str.startswith('layout_'+a.layout+'_')]
    need(not table.empty,'No selected pairs')
    profilepath=rr/'occupant_profiles.json';profiles=json.loads(profilepath.read_text())['profiles']
    need(ms['input_sha256'].get(str(profilepath))==digest(profilepath),'Profile provenance mismatch')
    out.mkdir(parents=True,exist_ok=True)
    for d in ['episodes','steps']:(out/d).mkdir(exist_ok=True)
    dump(out/'recovery_parameters.json',dict(parameters=PARAMS,scenarios=[dict(name=n,lateral_multiplier=l,capacity_multiplier=c,support_bonus=b,unknown_mu=u) for n,l,c,b,u in SCENARIOS],evidence='All numerical recovery and lateral parameters are hypothetical sensitivity values; not fitted to laboratory or clinical data.',limitations=LIMITS))
    rows=[];sens=[];errors=[];pair={};hashes={str(x):digest(x) for x in [root/'summary.json',root/'mechanism_summary.csv',rr/'summary.json',profilepath]}
    for row in table.itertuples(index=False):
        ident=f'{row.candidate_id}_{row.profile}';meta=dict(candidate_id=row.candidate_id,profile=row.profile,layout=row.layout,label=row.label)
        try:
            rp=rr/'routes'/ident/'route.json';sp=root/'steps'/f'{ident}.csv.gz';ep=root/'episodes'/f'{ident}.csv'
            need(ms['input_sha256'].get(str(rp))==digest(rp),'Route provenance mismatch')
            hashes.update({str(x):digest(x) for x in [rp,sp,ep]});c=json.loads(rp.read_text())
            need(c['candidate_id']==row.candidate_id and c['profile']==row.profile and c['layout']==row.layout and c['label']==row.label and c['units']=='m' and c['schema_version']==1,'Route identity mismatch')
            f,_=load_steps(sp,ep,row,shape(c['route']).length)
            need(int(row.journeys)*a.max_steps<=5_000_000,'Random array cap exceeded')
            (result,m,offset,support),sc=evaluate(f,c,profiles[row.profile],a.seed,a.max_steps)
            result.to_csv(out/'episodes'/f'{ident}.csv',index=False)
            step=f[['replicate','step_index','end_m','end_time_s','surface','friction_unresolved','friction_deficit','clearance_deficit']].copy()
            step['lateral_offset_m']=offset;step['potential_bar_support']=support
            for key,val in m.items():step[key]=val
            step.to_csv(out/'steps'/f'{ident}.csv.gz',index=False,compression='gzip')
            # Step-aligned controls for identical gait/geometry: P4 only capacity changes.
            if row.profile in ['P1','P3','P4','P2','P7']:
                pair[row.candidate_id,row.profile]=step[['replicate','step_index','lateral_offset_m','lateral_deficit_m','capacity','demand_lower','demand_upper','excess_lower','excess_upper']].to_numpy()
            rows.append(dict(**meta,status='PASS',balance=profiles[row.profile]['balance'],**sc['nominal']))
            sens.extend(dict(**meta,scenario=name,**v) for name,v in sc.items())
            print(ident,'PASS',flush=True)
        except Exception as ex:
            errors.append(dict(**meta,error=repr(ex)));rows.append(dict(**meta,status='ERROR'));print(ident,'ERROR',repr(ex),flush=True)
    controls=[]
    for cid in sorted(set(table.candidate_id)):
        for ref,other in [('P1','P4'),('P1','P3'),('P2','P7')]:
            x=pair.get((cid,ref));y=pair.get((cid,other));ok=False
            if x is not None and y is not None and x.shape==y.shape:
                ok=np.allclose(x[:,:4],y[:,:4],atol=EPS,rtol=1e-9)
                if other=='P4':ok=ok and np.allclose(x[:,5:7],y[:,5:7]) and np.allclose(y[:,4],x[:,4]*.6)
                elif other=='P3':ok=ok and np.allclose(x[:,4],y[:,4]) and np.all(y[:,5:7]>=x[:,5:7]-EPS)
                else:ok=ok and np.allclose(y[:,4],x[:,4]*.6) and np.all(y[:,5:7]>=x[:,5:7]-EPS)
                ok=ok and np.all(y[:,7:]>=x[:,7:]-EPS)
            controls.append(dict(candidate_id=cid,reference=ref,comparison=other,status='PASS' if ok else 'FAIL'))
    df=pd.DataFrame(rows);df.to_csv(out/'recovery_summary.csv',index=False);pd.DataFrame(sens).to_csv(out/'sensitivity.csv',index=False);pd.DataFrame(controls).to_csv(out/'paired_controls.csv',index=False);pd.DataFrame(errors,columns=['candidate_id','profile','layout','label','error']).to_csv(out/'errors.csv',index=False)
    counts=Counter(df.status);failed=sum(c['status']!='PASS' for c in controls)
    summary=dict(requested_pairs=len(table),status=dict(counts),journeys=int(df.get('journeys',pd.Series(dtype=float)).sum()),steps=int(df.get('steps',pd.Series(dtype=float)).sum()),sensitivity_rows=len(sens),paired_controls=len(controls),failed_controls=failed,seed=a.seed,input_sha256=hashes,limitations=LIMITS)
    dump(out/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='input_sha256'},indent=2))
    if errors or failed:raise SystemExit(1)

if __name__=='__main__':main()
