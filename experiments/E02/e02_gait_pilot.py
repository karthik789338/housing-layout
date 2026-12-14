"""SafeRetrofit E02a: stochastic step and friction-demand exposure pilot.
Run from project root. No clinical fall or injury probabilities are estimated.
Uses fixed E01 routes; larger footprint failures are route-specific, not home failures.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from shapely.geometry import shape, LineString, box

ROOT=Path('results/E01/integrated_pilot')
OUT=Path('results/E02/gait_pilot')
EPS=1e-7
DOI='10.1038/s41598-024-81361-7'
# (mean stride m, CV; speed m/s, CV; minimum foot clearance mm, CV)
# Table 1 describes simulated gait models, not population measurements.
STABLE=(.95,.0099,.75,.0052,18.1,.231)
LOW_CLEARANCE=(.88,.0729,.69,.108,14.6,.459)

def profile(gait,radius,mu,aid,vision,balance,evidence):
    return dict(stride_mean_m=gait[0],stride_cv=gait[1],speed_mean_mps=gait[2],speed_cv=gait[3],mfc_mean_mm=gait[4],mfc_cv=gait[5],radius_m=radius,friction_demand_mean=mu,friction_demand_cv=.20,mobility_aid=aid,vision=vision,balance=balance,gait_evidence=evidence,friction_demand_evidence='ASSUMED_SCENARIO_NOT_MEASURED_RCOF',footprint_evidence='ASSUMED_CIRCULAR_PROXY')
PROFILES={
 'P1':profile(STABLE,.20,.18,'none','reference','reference','Izumi Table 1 elderly non-faller simulation'),
 'P2':profile(LOW_CLEARANCE,.20,.24,'none','reference','reference','Izumi Table 1 elderly faller simulation'),
 'P3':profile(STABLE,.20,.18,'none','reduced_low_light','reference','P1 gait held fixed; vision not yet modeled'),
 'P4':profile(STABLE,.20,.18,'none','reference','reduced','P1 gait held fixed; recovery not yet modeled'),
 'P5':profile((.80,.10,.60,.10,18.1,.231),.25,.18,'cane','reference','reference','Assumed gait with P1 clearance; no aid-specific empirical calibration'),
 'P6':profile((.65,.15,.50,.15,18.1,.231),.35,.18,'walker','reference','reference','Assumed gait with P1 clearance; no aid-specific empirical calibration'),
 'P7':profile(LOW_CLEARANCE,.20,.24,'none','reduced_low_light','reduced','P2 gait held fixed; vision and recovery pending')}
# Equal random draws for profiles with the same numeric gait assumptions.
# Different design scenarios within a layout share the same random draws.

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rng_seed(seed,layout):
    return int.from_bytes(hashlib.sha256(f'{seed}:{layout}'.encode()).digest()[:8],'little')

def lognormal(z,mean,cv):
    if not mean>0 or cv<0: raise ValueError('Invalid moments')
    variance=math.log1p(cv*cv)
    return np.exp(math.log(mean)-variance/2+math.sqrt(variance)*z)

def draws(seed,layout,n,max_steps):
    # Identical standard-normal draws for each layout; independent streams by trait.
    root=np.random.SeedSequence(rng_seed(seed,layout))
    return [np.random.default_rng(s).standard_normal((n,max_steps)) for s in root.spawn(4)]

def validate_partition(segments,L):
    if not segments: raise ValueError('Empty surface partition')
    last=0.
    for seg in segments:
        a,b=float(seg['start_m']),float(seg['end_m'])
        if not (math.isfinite(a) and math.isfinite(b) and abs(a-last)<=EPS and b>a and abs(b-a-float(seg['length_m']))<=EPS and isinstance(seg['surface'],str) and seg['surface']):raise ValueError('Invalid surface partition')
        last=b
    if abs(last-L)>EPS:raise ValueError('Incomplete surface partition')
    return np.array([s['end_m'] for s in segments]),np.array([s['surface']=='hard_floor' for s in segments])

def load_candidate(root,row):
    cid=row['candidate_id']; path=root/'candidates'/cid/'candidate.json'; c=json.loads(path.read_text())
    if c['candidate_id']!=cid or c['layout']!=row['layout'] or c['units']!='m' or c['schema_version']!=1:raise ValueError('Candidate identity/units mismatch')
    if c['lighting']['target_status']!='ATTAINED':raise ValueError('Unverified light target')
    line=shape(c['route']);free=shape(c['free']);L=line.length
    if not (line.geom_type=='LineString' and line.is_valid and L>0 and free.is_valid and free.covers(line)):raise ValueError('Invalid path/free geometry')
    clearance=line.distance(free.boundary)
    if abs(L-c['route_length_m'])>EPS or abs(clearance-c['clearance_m'])>EPS or clearance+EPS<c['radius_m']:raise ValueError('Route validation mismatch')
    ends,known=validate_partition(c['surface_segments'],L)
    known_distance=sum(s['length_m'] for s in c['surface_segments'] if s['surface']=='hard_floor')
    if abs(known_distance-c['material']['hard_floor_route_m'])>EPS:raise ValueError('Hard-floor exposure mismatch')
    if abs(float(row['route_length_m'])-L)>EPS or abs(float(row['clearance_m'])-clearance)>EPS:raise ValueError('CSV route mismatch')
    lp=path.parent/c['lighting']['profile']; f=pd.read_csv(lp);d=f.distance_m.to_numpy(float);lux=f.active_lux.to_numpy(float)
    if len(d)<2 or not np.isfinite(d).all() or not np.isfinite(lux).all() or np.any(lux<0) or abs(d[0])>EPS or abs(d[-1]-L)>EPS or np.any(np.diff(d)<=0):raise ValueError('Invalid illumination profile')
    coords=np.asarray([line.interpolate(float(x)).coords[0] for x in d]);actual=f[['x_m','y_m']].to_numpy(float)
    if not np.isfinite(actual).all() or np.max(np.abs(coords-actual))>EPS:raise ValueError('Lighting path mismatch')
    delay=float(c['lighting']['activation_delay_s']);mu=float(c['material']['hard_floor_static_mu'])
    if not (math.isfinite(delay) and delay>=0 and math.isfinite(mu) and mu>0):raise ValueError('Invalid material/activation')
    return dict(c=c,L=L,clearance=clearance,ends=ends,known=known,d=d,lux=lux,delay=delay,mu=mu,hashes={str(path):digest(path),str(lp):digest(lp)})

def simulate(env,p,z,mu_override=None):
    L=env['L']; n,cap=z[0].shape
    steps=lognormal(z[0],p['stride_mean_m'],p['stride_cv'])/2
    speed=lognormal(z[1],p['speed_mean_mps'],p['speed_cv'])
    clearance=lognormal(z[2],p['mfc_mean_mm'],p['mfc_cv'])
    demand=lognormal(z[3],p['friction_demand_mean'],p['friction_demand_cv'])
    end_raw=np.cumsum(steps,axis=1)
    if np.any(end_raw[:,-1]<L):raise ValueError('Step cap exceeded; increase --max-steps')
    end=np.minimum(end_raw,L);start=np.column_stack((np.zeros(n),end[:,:-1]));ds=end-start; used=ds>0
    time=np.cumsum(ds/speed,axis=1);t0=np.column_stack((np.zeros(n),time[:,:-1]));duration=time[:,-1]
    delay=env['delay']; dark=np.sum(np.minimum(ds,np.maximum(0.,delay-t0)*speed),axis=1)
    # One point contact at each step endpoint; no finite contact patch or turn dynamics.
    ind=np.minimum(np.searchsorted(env['ends'],end,side='right'),len(env['ends'])-1)
    known=env['known'][ind]&used;unknown=used&~known
    mu=env['mu'] if mu_override is None else float(mu_override)
    if not math.isfinite(mu) or mu<=0:raise ValueError('Invalid friction scenario')
    neg=known&(demand>mu)
    lux=np.interp(end,env['d'],env['lux']);lux=np.where(time>=delay,lux,0.)
    count=used.sum(axis=1);kc=known.sum(axis=1);uc=unknown.sum(axis=1);nc=neg.sum(axis=1)
    if not np.all(kc+uc==count) or np.any(nc>kc) or not np.allclose(ds.sum(axis=1),L,atol=EPS) or np.any(dark>L+EPS):raise ValueError('Exposure consistency failure')
    return pd.DataFrame(dict(replicate=np.arange(n),steps=count,travel_time_s=duration,mean_progress_speed_mps=L/duration,mean_realized_step_m=L/count,mean_sampled_mfc_mm=np.sum(np.where(used,clearance,0.),axis=1)/count,min_sampled_mfc_mm=np.min(np.where(used,clearance,np.inf),axis=1),known_floor_contacts=kc,unknown_floor_contacts=uc,negative_margin_contacts=nc,any_known_negative=nc>0,any_negative_or_unknown=(nc+uc)>0,unlit_distance_m=dark,unlit_time_s=np.minimum(duration,delay),mean_contact_lux=np.sum(np.where(used,lux,0.),axis=1)/count))

def summarize(df):
    n=len(df);k=int(df.known_floor_contacts.sum());u=int(df.unknown_floor_contacts.sum());neg=int(df.negative_margin_contacts.sum());lo=float(df.any_known_negative.mean());hi=float(df.any_negative_or_unknown.mean())
    return dict(replicates=n,mean_steps=float(df.steps.mean()),mean_travel_time_s=float(df.travel_time_s.mean()),mean_progress_speed_mps=float(df.mean_progress_speed_mps.mean()),mean_realized_step_m=float(df.mean_realized_step_m.mean()),mean_sampled_mfc_mm=float(df.mean_sampled_mfc_mm.mean()),known_contacts=k,unknown_contacts=u,negative_margin_contacts=neg,negative_margin_fraction_known=neg/k if k else None,unknown_contact_fraction=u/(k+u),any_deficit_lower=lo,any_deficit_upper=hi,lower_mc_se=math.sqrt(lo*(1-lo)/n),upper_mc_se=math.sqrt(hi*(1-hi)/n),mean_unlit_distance_m=float(df.unlit_distance_m.mean()),mean_contact_lux=float(df.mean_contact_lux.mean()))

def self_test():
    seg=[dict(start_m=0.,end_m=1.,length_m=1.,surface='hard_floor'),dict(start_m=1.,end_m=2.,length_m=1.,surface='rug')]
    ends,k=validate_partition(seg,2.)
    p=profile((1.,0.,.5,0.,20.,0.),.20,.3,'none','ref','ref','test');p['friction_demand_cv']=0.
    e=dict(L=2.,ends=ends,known=k,d=np.array([0.,2.]),lux=np.array([10.,10.]),delay=2.,mu=.15)
    z=[np.zeros((4,20)) for _ in range(4)]; r=simulate(e,p,z)
    assert (r.steps==4).all() and np.allclose(r.travel_time_s,4.) and np.allclose(r.unlit_distance_m,1.)
    assert (r.known_floor_contacts==1).all() and (r.unknown_floor_contacts==3).all() and (r.negative_margin_contacts==1).all()
    assert (simulate(e,p,z,.6).negative_margin_contacts==0).all()
    assert np.allclose(simulate(dict(e,delay=0.),p,z).mean_contact_lux,10.)
    assert np.allclose(simulate(dict(e,delay=10.),p,z).unlit_distance_m,2.)
    assert summarize(r)['any_deficit_lower']==1. and summarize(r)['any_deficit_upper']==1.
    assert summarize(simulate(e,p,z,.6))['any_deficit_upper']==1.
    assert np.array_equal(draws(1,'A',2,3)[0],draws(1,'A',2,3)[0])
    try:validate_partition(seg[1:],2.)
    except ValueError:pass
    else:raise AssertionError('Gap accepted')
    # Statistical moment check for lognormal distribution, independent of trajectory clipping.
    x=lognormal(np.random.default_rng(1).standard_normal(200000),14.6,.459)
    assert abs(x.mean()/14.6-1)<.01 and abs(x.std()/x.mean()-.459)<.01
    print('[PASS] positive gait moments, exact deterministic travel, interval boundary/unknown handling, friction monotonicity, activation limits, reproducible draws, partition rejection')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--input',type=Path,default=ROOT);ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--layout',choices=list('ABCD'));ap.add_argument('--replicates',type=int,default=1000);ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--max-steps',type=int,default=256);a=ap.parse_args()
    if a.self_test:self_test();return
    if not 1<=a.replicates<=100000 or not 1<=a.max_steps<=4096 or a.replicates*a.max_steps>5_000_000:raise ValueError('Invalid or excessive sample size')
    table=pd.read_csv(a.input/'integrated_candidates.csv');assert table.candidate_id.is_unique
    if a.layout:table=table[table.layout.str.startswith('layout_'+a.layout+'_')]
    if table.empty:raise ValueError('No selected candidates')
    out=a.output;out.mkdir(parents=True,exist_ok=True);(out/'episodes').mkdir(exist_ok=True)
    dump(out/'occupant_profiles.json',dict(profiles=PROFILES,source_doi=DOI,assumptions='Independent positive lognormal stride, speed, MFC and friction demand. All friction-demand values and aid dimensions are hypothetical. P3/P4 share P1 gait; P7 shares P2 gait. No vision or balance effects applied yet.'))
    rows=[];sens=[];errors=[];hashes={str(a.input/'integrated_candidates.csv'):digest(a.input/'integrated_candidates.csv')}
    for _,row in table.iterrows():
        cid=row.candidate_id
        try:
            if row.status!='PASS' or row.target_status!='ATTAINED':raise ValueError('Upstream candidate not verified')
            env=load_candidate(a.input,row);hashes.update(env['hashes']);z=draws(a.seed,row.layout,a.replicates,a.max_steps)
        except Exception as exc:
            errors.append(dict(candidate_id=cid,profile='',error=repr(exc)))
            for pid in PROFILES:rows.append(dict(candidate_id=cid,layout=row.layout,label=row.label,profile=pid,status='INPUT_ERROR'))
            continue
        for pid,p in PROFILES.items():
            meta=dict(candidate_id=cid,layout=row.layout,label=row.label,profile=pid,radius_m=p['radius_m'],fixed_route_clearance_m=env['clearance'],route_length_m=env['L'],static_mu_scenario=env['mu'])
            if env['clearance']+EPS<p['radius_m']:
                rows.append(dict(**meta,status='FIXED_ROUTE_INSUFFICIENT'));print(cid,pid,'FIXED_ROUTE_INSUFFICIENT',flush=True);continue
            try:
                ep=simulate(env,p,z);stat=summarize(ep)
                # Sweep friction alone on identical gait, contact locations and route.
                prev=None
                for mu in (.15,.30,.60):
                    ss=summarize(simulate(env,p,z,mu))
                    neg=ss['negative_margin_contacts']
                    if prev is not None and neg>prev:raise ValueError('Friction monotonicity violation')
                    prev=neg;sens.append(dict(**meta,test_mu=mu,**ss))
                ep.to_csv(out/'episodes'/f'{cid}_{pid}.csv',index=False)
                rows.append(dict(**meta,status='PASS',**stat));print(cid,pid,'PASS',flush=True)
            except Exception as exc:
                errors.append(dict(candidate_id=cid,profile=pid,error=repr(exc)));rows.append(dict(**meta,status='SIMULATION_ERROR'));print(cid,pid,'ERROR',repr(exc),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'gait_summary.csv',index=False);pd.DataFrame(sens).to_csv(out/'friction_sensitivity.csv',index=False);pd.DataFrame(errors,columns=['candidate_id','profile','error']).to_csv(out/'errors.csv',index=False)
    status=Counter(df.status);report=dict(selected_candidates=len(table),occupant_profiles=len(PROFILES),requested_pairs=len(rows),status=dict(status),replicates_per_feasible_pair=a.replicates,simulated_journeys=int(status['PASS']*a.replicates),seed=a.seed,friction_sensitivity_rows=len(sens),input_sha256=hashes,limitations='Fixed verified outbound paths only; no replanning for aids; step endpoints and independent lognormal draws are abstractions; assumed friction demand, unknown contact surfaces retained; no slip dynamics, obstacle crossing, visual detection, recovery, clinical fall probability or cost; no real-housing retrofits.')
    dump(out/'summary.json',report);print(json.dumps({k:v for k,v in report.items() if k!='input_sha256'},indent=2));
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
