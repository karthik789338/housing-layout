"""E03: route-conditioned visibility and timely detection scenario pilot.
Uses E02b fixed installations and exact gait draws. Not a calibrated visual,
trip, or fall probability model. Run from SafeRetrofit project root.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import Point, LineString, box, shape
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'E02'))
import e02_gait_pilot as gait

ROOT=Path('results/E02/route_pilot')
OUT=Path('results/E03/visibility_pilot')
EPS=1e-7
PARAMS=dict(eye_height_m=1.5,lookahead_m=2.,observation_spacing_m=.10,
            preparation_time_s=.50,half_light_reference_lux=1.,
            half_light_reduced_lux=5.,half_angle_arcmin=10.,
            geometric_cue_floor=.25,threshold_median=.15,threshold_cv=.25,
            floor_reflectance=.30)
SOURCES=[
 dict(doi='10.1177/19375867221113067',role='Nighttime bathroom journey lighting study; motivates context, not coefficient calibration'),
 dict(url='https://pubmed.ncbi.nlm.nih.gov/24987813/',role='Poor light and precision walking in age-related macular degeneration'),
 dict(doi='10.1016/j.gaitpost.2026.110296',role='Obstacle contrast, height and central vision loss; motivates variables, not threshold calibration'),
 dict(doi='10.1177/1477153509102343',role='Peripheral obstacle detection and illuminance; outdoor task, not transferable numerical calibration')]
SCENARIOS=[('nominal',1.,1.,None),('lower_light',.5,1.,None),('higher_light',2.,1.,None),
           ('easier_threshold',1.,.5,None),('harder_threshold',1.,2.,None),
           ('neutral_contrast',1.,1.,0.),('high_contrast',1.,1.,5/6)]


def intervals(line,foot):
    # Preserve repeated crossings, using segment-local projections.
    spans=[];offset=0.
    for a,b in zip(line.coords,list(line.coords)[1:]):
        seg=LineString([a,b]);length=seg.length
        if length<=EPS:continue
        hit=seg.intersection(foot)
        for g in ([hit] if hit.geom_type=='LineString' else getattr(hit,'geoms',[])):
            if g.geom_type=='LineString' and g.length>EPS:
                u,v=sorted([seg.project(Point(g.coords[0])),seg.project(Point(g.coords[-1]))])
                spans.append((offset+u,offset+v))
        offset+=length
    merged=[]
    for a,b in sorted(spans):
        if merged and a<=merged[-1][1]+EPS:merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    return merged


def door_foot(d):
    x,y=map(float,d['center']);w=float(d['width'])/2
    if d['orientation']=='vertical':return box(x-.06,y-w,x+.06,y+w)
    if d['orientation']=='horizontal':return box(x-w,y-.06,x+w,y+.06)
    raise ValueError('Unknown doorway orientation')


def events(c,line):
    items=[(f['name'],shape(f['footprint']),float(f['z_max_m'])) for f in c['floor_features']]
    items.extend(('threshold:'+d['name'],door_foot(d),float(d['threshold_m'])) for d in c['doorways'])
    out=[];spans=[]
    for name,foot,h in items:
        if not foot.is_valid or not math.isfinite(h) or h<0:raise ValueError('Invalid feature')
        if h<=EPS:continue
        for j,(a,b) in enumerate(intervals(line,foot)):
            # This pilot treats upward edges; beginning on a feature is not an upward crossing.
            spans.append((a,b,name))
            if a>EPS:out.append(dict(event_id=f'{name}:{j}',feature=name,entry_m=a,exit_m=b,height_m=h))
    spans.sort()
    for left,right in zip(spans,spans[1:]):
        if right[0]<left[1]-EPS:raise ValueError('Overlapping raised features need composite height handling')
        if abs(right[0]-left[1])<=EPS:raise ValueError('Adjacent raised features need composite height handling')
    return sorted(out,key=lambda e:e['entry_m'])


def trajectory(p,z,L):
    step=gait.lognormal(z[0],p['stride_mean_m'],p['stride_cv'])/2
    speed=gait.lognormal(z[1],p['speed_mean_mps'],p['speed_cv'])
    mfc=gait.lognormal(z[2],p['mfc_mean_mm'],p['mfc_cv'])
    raw=np.cumsum(step,axis=1)
    if np.any(raw[:,-1]<L):raise ValueError('Step cap exceeded')
    end=np.minimum(raw,L);start=np.column_stack((np.zeros(len(end)),end[:,:-1]));ds=end-start
    cap=int((ds>0).sum(axis=1).max());start,end,ds,speed,mfc=[x[:,:cap] for x in (start,end,ds,speed,mfc)]
    return start,end,ds,speed,mfc


def times_at(traj,positions):
    start,end,ds,speed,_=traj
    return np.column_stack([np.sum(np.minimum(ds,np.maximum(0.,s-start))/speed,axis=1) for s in positions])


def observations(line,free,event,d,lux,params=PARAMS):
    s=event['entry_m'];h=event['height_m'];first=max(0.,s-params['lookahead_m'])
    # Include the earliest location and use a fixed maximum spatial sampling gap.
    n=max(1,math.ceil((s-first)/params['observation_spacing_m']))
    positions=np.linspace(first,s,n+1)[:-1]
    target=line.interpolate(s)
    # Local horizontal illuminance sampled slightly inside the raised feature.
    target_s=min(event['exit_m'],s+.01)
    target_lux=float(np.interp(target_s,d,lux))
    angle=[];visible=[];dist=[]
    H=params['eye_height_m']
    for x in positions:
        origin=line.interpolate(float(x));r=origin.distance(target);dist.append(r)
        # Planar line of sight is conservative; ignores gaze, height of blockers and self-occlusion.
        visible.append(r>EPS and free.covers(LineString([origin,target])))
        angle.append(max(0.,math.atan2(H,r)-math.atan2(H-h,r)))
    return positions,np.array(angle),np.array(visible,bool),np.array(dist),target_lux


def thresholds(seed,layout,event_id,n,params=PARAMS):
    key=int.from_bytes(hashlib.sha256(f'E03:{seed}:{layout}:{event_id}'.encode()).digest()[:8],'little')
    sigma=math.sqrt(math.log1p(params['threshold_cv']**2))
    return params['threshold_median']*np.exp(sigma*np.random.default_rng(key).standard_normal(n))


def evaluate(traj,event,obs,delay,reduced,threshold,contrast,light_scale=1.,threshold_scale=1.,params=PARAMS):
    positions,angle,visible,dist,E=obs
    t=times_at(traj,positions);entry=times_at(traj,[event['entry_m']])[:,0]
    actual=np.where(t>=delay,E*light_scale,0.)
    half=params['half_light_reduced_lux'] if reduced else params['half_light_reference_lux']
    theta=math.radians(params['half_angle_arcmin']/60)
    cue=params['geometric_cue_floor']+(1-params['geometric_cue_floor'])*contrast
    score=actual/(actual+half)*(angle/(angle+theta))[None,:]*cue
    # Score is a scenario response index, not calibrated probability or clinical acuity.
    detected=(score>=threshold[:,None]*threshold_scale)&visible[None,:]
    lead=entry[:,None]-t
    timely=detected & (lead+EPS>=params['preparation_time_s'])
    first=np.argmax(detected,axis=1);any_detect=detected.any(axis=1);any_timely=timely.any(axis=1)
    first_time=np.where(any_detect,t[np.arange(len(entry)),first],np.nan)
    # First step whose endpoint reaches the edge; no foot trajectory is modeled.
    start,end,ds,speed,mfc=traj
    idx=np.argmax((end+EPS>=event['entry_m'])&(ds>0),axis=1)
    eligible=visible[None,:] & (lead+EPS>=params['preparation_time_s'])
    max_score=np.max(np.where(eligible,score,0.),axis=1)
    return dict(entry_time_s=entry,detected=any_detect,timely_detected=any_timely,
                first_detection_time_s=first_time,detection_lead_s=entry-first_time,
                any_geometric_timely_opportunity=eligible.any(axis=1),
                max_timely_visibility_index=max_score,threshold=threshold*threshold_scale,
                crossing_step_index=idx,unadapted_mfc_mm=mfc[np.arange(len(entry)),idx])


def load_pair(root,row,profile):
    folder=root/'routes'/f'{row.candidate_id}_{row.profile}'
    rp=folder/'route.json';lp=folder/'route_illuminance.csv';ep=root/'episodes'/f'{row.candidate_id}_{row.profile}.csv'
    c=json.loads(rp.read_text());f=pd.read_csv(lp);old=pd.read_csv(ep)
    if c['candidate_id']!=row.candidate_id or c['profile']!=row.profile or c['layout']!=row.layout or c['units']!='m':raise ValueError('Route identity mismatch')
    if c['route_status']!=row.status or c['schema_version']!=1:raise ValueError('Unverified route schema')
    line=shape(c['route']);free=shape(c['free']);L=line.length
    if not line.is_valid or not free.is_valid or not free.covers(line) or line.distance(free.boundary)+EPS<profile['radius_m']:raise ValueError('Invalid route clearance')
    if abs(L-float(row.route_length_m))>EPS or abs(L-c['route_length_m'])>EPS:raise ValueError('Length mismatch')
    d=f.distance_m.to_numpy(float);lux=f.active_lux.to_numpy(float)
    if len(d)<2 or abs(d[0])>EPS or abs(d[-1]-L)>EPS or np.any(np.diff(d)<=0) or not np.isfinite(lux).all() or np.any(lux<0) or not np.isfinite(d).all():raise ValueError('Invalid profile')
    xy=np.array([line.interpolate(float(v)).coords[0] for v in d]);actual=f[['x_m','y_m']].to_numpy(float)
    if not np.isfinite(actual).all() or not np.allclose(xy,actual,rtol=0,atol=EPS):raise ValueError('Profile/path mismatch')
    if not np.array_equal(old.replicate.to_numpy(),np.arange(len(old))):raise ValueError('Episode IDs invalid')
    return c,line,free,d,lux,old,{str(p):gait.digest(p) for p in (rp,lp,ep)}


def self_test():
    line=LineString([(0,0),(4,0)]);free=box(-1,-1,5,1)
    c=dict(floor_features=[dict(name='rug',footprint=box(1,-.2,1.5,.2).__geo_interface__,z_max_m=.012)],doorways=[])
    ev=events(c,line);assert len(ev)==1 and ev[0]['entry_m']==1.
    assert intervals(LineString([(0,0),(3,0),(0,0)]),box(1,-.2,2,.2))==[[1.,2.],[4.,5.]]
    p=gait.PROFILES['P1'];z=gait.draws(2026,'test',20,256);tr=trajectory(p,z,4.)
    obs=observations(line,free,ev[0],np.array([0.,4.]),np.array([10.,10.]))
    q=np.full(20,.05)
    a=evaluate(tr,ev[0],obs,0.,False,q,.8);b=evaluate(tr,ev[0],obs,100.,False,q,.8)
    assert a['timely_detected'].all() and not b['detected'].any()
    for kw in [dict(reduced=True),dict(light_scale=.1),dict(threshold_scale=3.)]:
        args=dict(delay=0.,reduced=False,threshold=q,contrast=.8);args.update(kw)
        r=evaluate(tr,ev[0],obs,**args);assert np.all(r['timely_detected']<=a['timely_detected'])
    assert np.all(evaluate(tr,ev[0],obs,0.,False,q,0.)['timely_detected']<=a['timely_detected'])
    assert not events(dict(floor_features=[],doorways=[]),line)
    assert np.array_equal(thresholds(1,'A','rug:0',20),thresholds(1,'A','rug:0',20))
    bent=LineString([(0,0),(2,0),(2,2)]);domain=box(-.5,-.5,2.5,.5).union(box(1.8,-.5,2.5,2.5))
    o=observations(bent,domain,dict(entry_m=3.2,exit_m=3.4,height_m=.012),np.array([0.,4.]),np.array([10.,10.]))
    assert (~o[2]).any() and o[2].any()
    print('[PASS] repeated crossings, upward edge extraction, darkness, light/vision/contrast/threshold monotonicity, no-feature control, paired draws, corner occlusion')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--input',type=Path,default=ROOT);ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--layout',choices=list('ABCD'));ap.add_argument('--replicates',type=int,default=1000);ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--max-steps',type=int,default=256);a=ap.parse_args()
    if a.self_test:self_test();return
    if not (1<=a.replicates and 1<=a.max_steps<=4096 and a.replicates*a.max_steps<=5_000_000):raise ValueError('Invalid sample size')
    root=a.input;table=pd.read_csv(root/'route_summary.csv');report=json.loads((root/'summary.json').read_text());profiles=json.loads((root/'occupant_profiles.json').read_text())['profiles']
    if a.seed!=report['seed'] or a.replicates!=report['replicates_per_feasible_pair']:raise ValueError('Match E02b seed and replicate count to reproduce trajectories')
    if table.duplicated(['candidate_id','profile']).any():raise ValueError('Duplicate pair')
    if a.layout:table=table[table.layout.str.startswith('layout_'+a.layout+'_')]
    if table.empty:raise ValueError('No pairs')
    out=a.output;out.mkdir(parents=True,exist_ok=True);(out/'events').mkdir(exist_ok=True);(out/'episodes').mkdir(exist_ok=True)
    gait.dump(out/'visibility_parameters.json',dict(parameters=PARAMS,scenarios=SCENARIOS,evidence=SOURCES,calibration='All numerical visibility parameters are engineering assumptions; not fitted to source data.'))
    rows=[];sweep=[];error=[];catalog=[];hashes={str(root/f):gait.digest(root/f) for f in ['route_summary.csv','summary.json','occupant_profiles.json']};zcache={}
    for row in table.itertuples(index=False):
        meta=dict(candidate_id=row.candidate_id,profile=row.profile,layout=row.layout,label=row.label);ident=f'{row.candidate_id}_{row.profile}'
        try:
            if row.status not in ('RETAINED','REPLANNED'):rows.append(dict(**meta,status='UPSTREAM_NOT_FEASIBLE'));continue
            p=profiles[row.profile];c,line,free,d,lux,old,hh=load_pair(root,row,p);hashes.update(hh)
            if len(old)!=a.replicates:raise ValueError('Episode count mismatch')
            if row.layout not in zcache:zcache[row.layout]=gait.draws(a.seed,row.layout,a.replicates,a.max_steps)
            tr=trajectory(p,zcache[row.layout],line.length)
            if not np.allclose(times_at(tr,[line.length])[:,0],old.travel_time_s,rtol=1e-9,atol=1e-9) or not np.array_equal((tr[2]>0).sum(axis=1),old.steps):raise ValueError('E02 gait replay mismatch')
            ev=events(c,line);delay=float(c['lighting']['activation_delay_s']);rho=float(c['lighting']['feature_reflectance']);base=PARAMS['floor_reflectance']
            if not math.isfinite(delay) or delay<0 or not 0<=rho<=1:raise ValueError('Invalid lighting parameters')
            contrast=abs(rho-base)/max(rho,base);reduced=p['vision']=='reduced_low_light'
            if p['vision'] not in ('reduced_low_light','reference'):raise ValueError('Unknown vision profile')
            n=a.replicates;scenario_results={s[0]:np.zeros((n,len(ev)),bool) for s in SCENARIOS};det=np.zeros((n,len(ev)),bool);frames=[]
            for j,e in enumerate(ev):
                obs=observations(line,free,e,d,lux);q=thresholds(a.seed,row.layout,e['event_id'],n)
                catalog.append(dict(**meta,**e,target_active_lux=obs[-1],reflectance_contrast_proxy=contrast,observation_count=len(obs[0]),planar_visible_count=int(obs[2].sum())))
                for name,ls,ts,co in SCENARIOS:
                    r=evaluate(tr,e,obs,delay,reduced,q,contrast if co is None else co,ls,ts)
                    scenario_results[name][:,j]=r['timely_detected']
                    if name=='nominal':
                        det[:,j]=r['detected'];frames.append(pd.DataFrame(dict(replicate=np.arange(n),event_id=e['event_id'],feature=e['feature'],entry_m=e['entry_m'],exit_m=e['exit_m'],height_m=e['height_m'],target_active_lux=obs[-1],reflectance_contrast_proxy=contrast,**r)))
            nom=scenario_results['nominal']
            for low,high in [('lower_light','nominal'),('nominal','higher_light'),('harder_threshold','nominal'),('nominal','easier_threshold'),('neutral_contrast','nominal'),('nominal','high_contrast')]:
                if np.any(scenario_results[low]&~scenario_results[high]):raise ValueError(f'Unexpected monotonicity: {low}/{high}')
            for name,arr in scenario_results.items():
                sweep.append(dict(**meta,scenario=name,journeys=n,raised_entries_per_journey=len(ev),timely_event_fraction=float(arr.mean()) if ev else None,any_untimely_fraction=float((~arr).any(axis=1).mean()),all_timely_fraction=float(arr.all(axis=1).mean()) if ev else None))
            # No-event journey has zero missed raised entries, not proof of visual safety.
            ep=pd.DataFrame(dict(replicate=np.arange(n),raised_entries=len(ev),detected_entries=det.sum(axis=1),timely_entries=nom.sum(axis=1),untimely_entries=(~nom).sum(axis=1),any_untimely_entry=(~nom).any(axis=1)))
            ep.to_csv(out/'episodes'/f'{ident}.csv',index=False)
            if frames:pd.concat(frames,ignore_index=True).to_csv(out/'events'/f'{ident}.csv',index=False)
            else:pd.DataFrame(columns=['replicate','event_id','feature','entry_m','exit_m','height_m','target_active_lux','reflectance_contrast_proxy','entry_time_s','detected','timely_detected','first_detection_time_s','detection_lead_s','any_geometric_timely_opportunity','max_timely_visibility_index','threshold','crossing_step_index','unadapted_mfc_mm']).to_csv(out/'events'/f'{ident}.csv',index=False)
            rows.append(dict(**meta,status='PASS',vision=p['vision'],journeys=n,raised_entries_per_journey=len(ev),event_evaluations=n*len(ev),timely_event_fraction=float(nom.mean()) if ev else None,detected_event_fraction=float(det.mean()) if ev else None,any_untimely_fraction=float(ep.any_untimely_entry.mean())))
            print(ident,'PASS',f'entries={len(ev)}',flush=True)
        except Exception as ex:
            error.append(dict(**meta,error=repr(ex)));rows.append(dict(**meta,status='ERROR'));print(ident,'ERROR',repr(ex),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'visibility_summary.csv',index=False);pd.DataFrame(sweep).to_csv(out/'sensitivity.csv',index=False);pd.DataFrame(catalog).to_csv(out/'event_catalog.csv',index=False);pd.DataFrame(error,columns=['candidate_id','profile','layout','label','error']).to_csv(out/'errors.csv',index=False)
    # Matched profile controls: same gait, route, and threshold draws. Reduced vision may only lower the scenario score.
    controls=[]
    for normal,reduced in [('P1','P3'),('P2','P7'),('P1','P4')]:
        pairs=df[(df.status=='PASS')&(df.profile==normal)].merge(df[(df.status=='PASS')&(df.profile==reduced)],on='candidate_id',suffixes=('_a','_b'))
        for r in pairs.itertuples():
            f1=pd.read_csv(out/'episodes'/f'{r.candidate_id}_{normal}.csv');f2=pd.read_csv(out/'episodes'/f'{r.candidate_id}_{reduced}.csv')
            equal=np.array_equal(f1.raised_entries,f2.raised_entries)
            valid=equal and (np.array_equal(f1.timely_entries,f2.timely_entries) if reduced=='P4' else bool((f2.timely_entries<=f1.timely_entries).all()))
            controls.append(dict(candidate_id=r.candidate_id,reference=normal,comparison=reduced,status='PASS' if valid else 'FAIL'))
    pd.DataFrame(controls).to_csv(out/'paired_controls.csv',index=False)
    counts=Counter(df.status);fails=sum(x['status']!='PASS' for x in controls)
    summary=dict(requested_pairs=len(table),status=dict(counts),journeys=int(counts['PASS']*a.replicates),nominal_event_evaluations=int(df.get('event_evaluations',pd.Series(dtype=float)).sum()),sensitivity_rows=len(sweep),paired_controls=len(controls),failed_controls=fails,seed=a.seed,input_sha256=hashes,limitations='Uncalibrated detection index; planar LOS conservative; horizontal feature illuminance proxy, reflectance not measured luminance; no gaze, adaptation, spectral effects, down-steps, actual obstacle crossing, clinical probabilities, transfer or return. Sensitivity scaling is counterfactual, not independently retraced lighting.')
    gait.dump(out/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='input_sha256'},indent=2))
    if error or fails:raise SystemExit(1)

if __name__=='__main__':main()
