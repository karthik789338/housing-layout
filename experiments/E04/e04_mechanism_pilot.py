"""E04a: paired slip-demand and upward-edge clearance-deficit scenarios.
Not a biomechanical fall simulation or a calibrated probability model.
Run from SafeRetrofit root; requires verified E02b and E03 outputs.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from shapely.geometry import shape
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'E02'),str(HERE.parent/'E03')]
import e02_gait_pilot as gait
import e03_visibility_pilot as vis

ROOT=Path('results/E02/route_pilot')
VIS=Path('results/E03/visibility_pilot')
OUT=Path('results/E04/mechanism_pilot')
EPS=1e-7
# (name, added clearance mm for timely detection, unknown friction, hard floor override)
SCENARIOS=[('nominal',10.,None,None),('no_adaptation',0.,None,None),
 ('lift_5mm',5.,None,None),('lift_20mm',20.,None,None),
 ('unknown_mu_015',10.,.15,None),('unknown_mu_030',10.,.30,None),
 ('unknown_mu_060',10.,.60,None),('hard_mu_015',10.,None,.15),
 ('hard_mu_030',10.,None,.30),('hard_mu_060',10.,None,.60)]
LIMITS=('Static friction-demand deficit and MFC-based upward-edge clearance deficit are proxies, not observed slip/trip/fall events. '
 'Timely detection adds a hypothetical clearance increment, not calibrated obstacle negotiation. '
 'Shared per-step MFC draw for multiple entries; step union avoids double counting. '
 'Unknown friction remains unresolved in nominal, with constant-value sensitivity cases only. '
 'No high-friction toe arrest, foot trajectory, dynamic balance, recovery, injury probability, transfer, return journey or real-home validation.')


def need(ok,msg):
    if not bool(ok):raise ValueError(msg)


def close(a,b,msg):
    need(np.allclose(a,b,rtol=1e-9,atol=EPS,equal_nan=False),msg)


def boolean(series):
    if pd.api.types.is_bool_dtype(series):return series.to_numpy(bool)
    vals=series.astype(str).str.lower();need(vals.isin(['true','false','1','0']).all(),'Invalid Boolean data')
    return vals.isin(['true','1']).to_numpy()


def make_contacts(c,p,z,tr):
    start,end,ds,speed,mfc=tr;used=ds>0
    ends,known=gait.validate_partition(c['surface_segments'],float(c['route_length_m']))
    idx=np.minimum(np.searchsorted(ends,end,side='right'),len(ends)-1)
    demand=gait.lognormal(z[3][:,:end.shape[1]],p['friction_demand_mean'],p['friction_demand_cv'])
    names=np.array([s['surface'] for s in c['surface_segments']],dtype=object)[idx]
    mu=float(c['material']['hard_floor_static_mu']);need(math.isfinite(mu) and mu>0,'Invalid static friction')
    time=np.cumsum(ds/speed,axis=1)
    return dict(start=start,end=end,used=used,demand=demand,known=known[idx]&used,time=time,mu=mu,names=names,mfc=mfc)


def verify_events(c,line,tr,ev,vep,n):
    catalog=vis.events(c,line);keys=[e['event_id'] for e in catalog]
    need(len(keys)==len(set(keys)),'Duplicate geometry events')
    need(len(vep)==n and np.array_equal(vep.replicate,np.arange(n)),'Invalid E03 episode IDs')
    need((vep.raised_entries==len(keys)).all(),'E03 event count mismatch')
    need(len(ev)==n*len(keys),'Missing E03 event rows')
    need(not ev.duplicated(['event_id','replicate']).any(),'Duplicate E03 event rows')
    need(set(ev.event_id)==set(keys),'Event identities mismatch')
    start,end,ds,speed,mfc=tr
    frames=[]
    for e in catalog:
        f=ev[ev.event_id==e['event_id']].sort_values('replicate').copy()
        need(np.array_equal(f.replicate,np.arange(n)),'Invalid event replicate IDs')
        need((f.feature==e['feature']).all(),'Feature mismatch')
        for k in ['entry_m','exit_m','height_m']:close(f[k],e[k],f'Event {k} mismatch')
        crossed=(end+vis.EPS>=e['entry_m'])&(ds>0);need(crossed.any(axis=1).all(),'Missing crossing step')
        idx=np.argmax(crossed,axis=1);need(np.array_equal(f.crossing_step_index,idx),'Crossing step mismatch')
        close(f.unadapted_mfc_mm,mfc[np.arange(n),idx],'MFC replay mismatch')
        close(f.entry_time_s,vis.times_at(tr,[e['entry_m']])[:,0],'Crossing time mismatch')
        timely=boolean(f.timely_detected);detected=boolean(f.detected)
        need(not np.any(timely&~detected),'Timely detection without detection')
        f['timely_detected']=timely;f['detected']=detected;frames.append(f)
    if frames:
        ev=pd.concat(frames,ignore_index=True)
        count=ev.groupby('replicate').timely_detected.sum().reindex(range(n)).to_numpy()
        detections=ev.groupby('replicate').detected.sum().reindex(range(n)).to_numpy()
    else:
        ev=ev.copy();count=np.zeros(n,int);detections=count.copy()
    need(np.array_equal(count,vep.timely_entries),'Timely count mismatch')
    need(np.array_equal(detections,vep.detected_entries),'Detection count mismatch')
    return ev


def compute(contacts,events,lift,unknown_mu=None,hard_mu=None):
    used=contacts['used'];known=contacts['known'];unknown=used&~known
    n,cap=used.shape
    mu=contacts['mu'] if hard_mu is None else hard_mu
    need(math.isfinite(mu) and mu>0 and math.isfinite(lift) and lift>=0,'Invalid scenario')
    if unknown_mu is not None:need(math.isfinite(unknown_mu) and unknown_mu>0,'Invalid unknown friction scenario')
    avail=np.where(known,mu,np.nan if unknown_mu is None else unknown_mu)
    avail=np.where(used,avail,np.nan)
    margin=avail-contacts['demand'];slip=(margin<0)&used
    unresolved=unknown if unknown_mu is None else np.zeros_like(unknown)
    friction_def=np.where(slip,-margin,0.)
    f=events.copy()
    # The edge height minus hypothetical effective minimum clearance is a proxy.
    # It is not a physical toe trajectory or an observed trip.
    r=f.replicate.to_numpy(int);k=f.crossing_step_index.to_numpy(int)
    need(np.all((r>=0)&(r<n)&(k>=0)&(k<cap)),'Invalid event index')
    need(used[r,k].all(),'Event mapped to unused step')
    h=f.height_m.to_numpy(float)*1000
    mfc=f.unadapted_mfc_mm.to_numpy(float)
    need(np.isfinite(h).all() and np.isfinite(mfc).all() and (h>0).all() and (mfc>0).all(),'Invalid edge/MFC data')
    timely=boolean(f.timely_detected)
    effective=mfc+lift*timely;gap=h-effective;trip=gap>0
    severity=np.maximum(gap,0.)
    trip_step=np.zeros((n,cap),float);np.maximum.at(trip_step,(r,k),severity)
    trip_mask=trip_step>0
    trip_events=np.bincount(r,weights=trip,minlength=n).astype(int)
    f['adaptation_mm']=lift*timely;f['effective_clearance_proxy_mm']=effective
    f['clearance_margin_mm']=-gap;f['clearance_deficit_mm']=severity;f['clearance_deficit']=trip
    both=slip&trip_mask;union=slip|trip_mask;upper=union|unresolved
    ep=pd.DataFrame(dict(replicate=np.arange(n),steps=used.sum(axis=1),known_floor_contacts=known.sum(axis=1),unknown_floor_contacts=unknown.sum(axis=1),unresolved_friction_contacts=unresolved.sum(axis=1),friction_deficit_steps=slip.sum(axis=1),known_friction_deficit_steps=(slip&known).sum(axis=1),clearance_deficit_events=trip_events,clearance_deficit_steps=trip_mask.sum(axis=1),coincident_deficit_steps=both.sum(axis=1),union_deficit_steps_lower=union.sum(axis=1),union_deficit_steps_upper=upper.sum(axis=1),sum_friction_deficit=friction_def.sum(axis=1),sum_edge_deficit_mm=np.bincount(r,weights=severity,minlength=n),max_edge_deficit_mm=trip_step.max(axis=1)))
    need((ep.union_deficit_steps_lower==ep.friction_deficit_steps+ep.clearance_deficit_steps-ep.coincident_deficit_steps).all(),'Union identity failed')
    need((ep.union_deficit_steps_upper<=ep.steps).all(),'Upper bound exceeds steps')
    need((ep.union_deficit_steps_lower<=ep.union_deficit_steps_upper).all(),'Bounds reversed')
    need((ep.clearance_deficit_steps<=ep.clearance_deficit_events).all(),'Event/step mismatch')
    return ep,f,dict(available=avail,margin=margin,slip=slip,trip=trip_mask,trip_severity=trip_step,unknown=unresolved,union=union,upper=upper)


def summarize(ep,ev):
    n=len(ep);steps=int(ep.steps.sum());events=len(ev);resolved=steps-int(ep.unresolved_friction_contacts.sum())
    return dict(journeys=n,steps=steps,raised_events=events,unresolved_friction_contacts=int(ep.unresolved_friction_contacts.sum()),unknown_contact_fraction=float(ep.unknown_floor_contacts.sum()/steps),friction_deficit_steps=int(ep.friction_deficit_steps.sum()),friction_deficit_fraction_resolved=float(ep.friction_deficit_steps.sum()/resolved) if resolved else None,clearance_deficit_events=int(ep.clearance_deficit_events.sum()),clearance_deficit_event_fraction=float(ep.clearance_deficit_events.sum()/events) if events else None,clearance_deficit_steps=int(ep.clearance_deficit_steps.sum()),coincident_deficit_steps=int(ep.coincident_deficit_steps.sum()),mean_union_deficit_steps_lower=float(ep.union_deficit_steps_lower.mean()),mean_union_deficit_steps_upper=float(ep.union_deficit_steps_upper.mean()),any_union_deficit_lower=float((ep.union_deficit_steps_lower>0).mean()),any_union_deficit_upper=float((ep.union_deficit_steps_upper>0).mean()),mean_sum_friction_deficit=float(ep.sum_friction_deficit.mean()),mean_sum_edge_deficit_mm=float(ep.sum_edge_deficit_mm.mean()),mean_max_edge_deficit_mm=float(ep.max_edge_deficit_mm.mean()))


def check_replay(ep,old):
    for a,b in [('steps','steps'),('known_floor_contacts','known_floor_contacts'),('unknown_floor_contacts','unknown_floor_contacts'),('known_friction_deficit_steps','negative_margin_contacts')]:
        need(np.array_equal(ep[a],old[b]),f'E02 regression mismatch: {a}')


def step_records(c,mat):
    r,k=np.where(c['used'])
    def at(x):return x[r,k]
    return pd.DataFrame(dict(replicate=r,step_index=k,start_m=at(c['start']),end_m=at(c['end']),end_time_s=at(c['time']),surface=at(c['names']),unadapted_mfc_mm=at(c['mfc']),friction_demand=at(c['demand']),available_mu=at(mat['available']),friction_margin=at(mat['margin']),friction_unresolved=at(mat['unknown']),friction_deficit=at(mat['slip']),clearance_deficit=at(mat['trip']),max_clearance_deficit_mm=at(mat['trip_severity']),union_deficit_lower=at(mat['union']),union_deficit_upper=at(mat['upper'])))


def controls_check(data):
    results=[]
    for cid in sorted(set(k[0] for k in data)):
        for ref,other in [('P1','P3'),('P2','P7'),('P1','P4')]:
            if (cid,ref) not in data or (cid,other) not in data:continue
            a,b=data[cid,ref],data[cid,other]
            friction=np.array_equal(a.known_friction_deficit_steps,b.known_friction_deficit_steps)
            if other=='P4':ok=friction and a.equals(b)
            else:ok=friction and (b.clearance_deficit_events>=a.clearance_deficit_events).all() and (b.union_deficit_steps_lower>=a.union_deficit_steps_lower).all()
            results.append(dict(candidate_id=cid,reference=ref,comparison=other,status='PASS' if ok else 'FAIL'))
    return results


def self_test():
    p=gait.profile((1.,0.,.5,0.,8.,0.),.2,.3,'none','reference','reference','test');p['friction_demand_cv']=0.
    from shapely.geometry import LineString,box
    line=LineString([(0,0),(2,0)]);z=[np.zeros((3,16)) for _ in range(4)];tr=vis.trajectory(p,z,2.)
    c=dict(route_length_m=2.,surface_segments=[dict(start_m=0.,end_m=1.,length_m=1.,surface='hard_floor'),dict(start_m=1.,end_m=2.,length_m=1.,surface='rug')],material=dict(hard_floor_static_mu=.15),floor_features=[dict(name='a',footprint=box(.15,-.2,.2,.2).__geo_interface__,z_max_m=.012),dict(name='b',footprint=box(.3,-.2,.35,.2).__geo_interface__,z_max_m=.011)],doorways=[])
    con=make_contacts(c,p,z,tr);ev=[]
    for e in vis.events(c,line):
        ev.append(pd.DataFrame(dict(**e,replicate=np.arange(3),crossing_step_index=0,unadapted_mfc_mm=8.,entry_time_s=e['entry_m']/.5,timely_detected=[True,False,True],detected=[True,False,True])))
    ev=pd.concat(ev,ignore_index=True);vep=pd.DataFrame(dict(replicate=np.arange(3),raised_entries=2,timely_entries=[2,0,2],detected_entries=[2,0,2]));ev=verify_events(c,line,tr,ev,vep,3)
    ep,f,m=compute(con,ev,0.)
    need((ep.clearance_deficit_events==2).all() and (ep.clearance_deficit_steps==1).all(),'Multiple entries same step')
    need((ep.coincident_deficit_steps==1).all() and (ep.union_deficit_steps_lower==1).all(),'Slip/trip union')
    need((ep.union_deficit_steps_upper==4).all(),'Unknown bound')
    up,_,_=compute(con,ev,10.);need(up.clearance_deficit_events.tolist()==[0,2,0],'Timely lift')
    hi,_,_=compute(con,ev,0.,.6,.6);need((hi.friction_deficit_steps==0).all() and (hi.union_deficit_steps_lower==hi.union_deficit_steps_upper).all(),'Resolved friction')
    empty,_,_=compute(con,ev.iloc[:0],10.);need((empty.clearance_deficit_events==0).all(),'Zero obstacles')
    old=gait.simulate(dict(L=2.,ends=np.array([1.,2.]),known=np.array([True,False]),d=np.array([0.,2.]),lux=np.array([1.,1.]),delay=0.,mu=.15),p,z);check_replay(ep,old)
    need(len(step_records(con,m))==12,'Step records')
    bad=ev.copy();bad.loc[bad.index[0],'crossing_step_index']=1
    try:verify_events(c,line,tr,bad,vep,3)
    except ValueError:pass
    else:raise AssertionError('Bad event accepted')
    print('[PASS] replay, event validation, shared-step deduplication, friction/edge overlap, unknown bounds, timely adaptation, no-obstacle control, step records')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--route-input',type=Path,default=ROOT);ap.add_argument('--visibility-input',type=Path,default=VIS);ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--layout',choices=list('ABCD'));ap.add_argument('--replicates',type=int,default=1000);ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--max-steps',type=int,default=256);a=ap.parse_args()
    if a.self_test:self_test();return
    n=a.replicates;need(n>0 and a.max_steps>0 and n*a.max_steps<=5_000_000,'Invalid sample size')
    rr,vr=a.route_input,a.visibility_input;rs=json.loads((rr/'summary.json').read_text());vs=json.loads((vr/'summary.json').read_text())
    need(rs['seed']==vs['seed']==a.seed and rs['replicates_per_feasible_pair']==n,'Match E02/E03 seed and replicates')
    need(vs['failed_controls']==0 and set(vs['status'])=={'PASS'},'E03 contains failures')
    table=pd.read_csv(rr/'route_summary.csv');vtable=pd.read_csv(vr/'visibility_summary.csv');profiles=json.loads((rr/'occupant_profiles.json').read_text())['profiles']
    need(not table.duplicated(['candidate_id','profile']).any() and not vtable.duplicated(['candidate_id','profile']).any(),'Duplicate pair')
    if a.layout:table=table[table.layout.str.startswith('layout_'+a.layout+'_')]
    need(not table.empty,'No selected pairs');vindex=vtable.set_index(['candidate_id','profile'])
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    for d in ['episodes','events','steps']:(out/d).mkdir(exist_ok=True)
    gait.dump(out/'mechanism_parameters.json',dict(scenarios=[dict(name=s,lift_mm=l,unknown_mu=u,hard_floor_mu_override=h) for s,l,u,h in SCENARIOS],evidence='Gait and material assumptions inherited from E01–E03; added clearance scenarios are hypothetical, not literature-calibrated.',limitations=LIMITS))
    rows=[];sens=[];errors=[];paired={};hashes={str(p):gait.digest(p) for p in [rr/'summary.json',rr/'route_summary.csv',rr/'occupant_profiles.json',vr/'summary.json',vr/'visibility_summary.csv']};cache={}
    for row in table.itertuples(index=False):
        ident=f'{row.candidate_id}_{row.profile}';meta=dict(candidate_id=row.candidate_id,profile=row.profile,layout=row.layout,label=row.label)
        try:
            need(row.status in ('RETAINED','REPLANNED'),'E02 route not feasible');vrow=vindex.loc[(row.candidate_id,row.profile)]
            need(vrow.status=='PASS' and vrow.journeys==n and vrow.layout==row.layout and vrow.label==row.label,'E03 identity mismatch')
            p=profiles[row.profile];c,line,free,d,lux,old,hh=vis.load_pair(rr,row,p)
            # E03 must have used these exact upstream route inputs.
            for path,digest in hh.items():need(vs['input_sha256'].get(path)==digest,f'E03 source hash mismatch: {path}')
            hashes.update(hh);need(len(old)==n,'E02 count mismatch')
            if row.layout not in cache:cache[row.layout]=gait.draws(a.seed,row.layout,n,a.max_steps)
            z=cache[row.layout];tr=vis.trajectory(p,z,line.length);close(vis.times_at(tr,[line.length])[:,0],old.travel_time_s,'E02 travel time mismatch')
            ef=vr/'events'/f'{ident}.csv';vf=vr/'episodes'/f'{ident}.csv';hashes.update({str(x):gait.digest(x) for x in [ef,vf]})
            ev=verify_events(c,line,tr,pd.read_csv(ef),pd.read_csv(vf),n);need(len(ev)==vrow.event_evaluations,'E03 summary count mismatch')
            con=make_contacts(c,p,z,tr);nom=None;checks={};local_sens=[]
            for name,lift,unknown,hard in SCENARIOS:
                ep,f,mat=compute(con,ev,lift,unknown,hard);checks[name]=ep
                local_sens.append(dict(**meta,scenario=name,lift_mm=lift,unknown_mu=unknown,hard_floor_mu_override=hard,**summarize(ep,f)))
                if name=='nominal':nom=(ep,f,mat)
            for lo,hi in [('lift_20mm','nominal'),('nominal','lift_5mm'),('lift_5mm','no_adaptation')]:need((checks[lo].clearance_deficit_events<=checks[hi].clearance_deficit_events).all(),'Adaptation monotonicity failed')
            for lo,hi in [('hard_mu_060','hard_mu_030'),('hard_mu_030','hard_mu_015'),('unknown_mu_060','unknown_mu_030'),('unknown_mu_030','unknown_mu_015')]:need((checks[lo].friction_deficit_steps<=checks[hi].friction_deficit_steps).all(),'Friction monotonicity failed')
            ep,f,mat=nom;check_replay(ep,old)
            for name in ['unknown_mu_015','unknown_mu_030','unknown_mu_060']:
                s=checks[name];need((s.union_deficit_steps_lower>=ep.union_deficit_steps_lower).all() and (s.union_deficit_steps_lower<=ep.union_deficit_steps_upper).all(),'Unknown scenario outside nominal bounds')
            ep.to_csv(out/'episodes'/f'{ident}.csv',index=False);f.to_csv(out/'events'/f'{ident}.csv.gz',index=False,compression='gzip');step_records(con,mat).to_csv(out/'steps'/f'{ident}.csv.gz',index=False,compression='gzip')
            paired[row.candidate_id,row.profile]=ep;rows.append(dict(**meta,status='PASS',**summarize(ep,f)));sens.extend(local_sens);print(ident,'PASS',f'events={len(f)}',flush=True)
        except Exception as ex:
            errors.append(dict(**meta,error=repr(ex)));rows.append(dict(**meta,status='ERROR'));print(ident,'ERROR',repr(ex),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'mechanism_summary.csv',index=False);pd.DataFrame(sens).to_csv(out/'sensitivity.csv',index=False);pd.DataFrame(errors,columns=['candidate_id','profile','layout','label','error']).to_csv(out/'errors.csv',index=False)
    controls=controls_check(paired);pd.DataFrame(controls).to_csv(out/'paired_controls.csv',index=False)
    counts=Counter(df.status);failed=sum(x['status']!='PASS' for x in controls)
    summary=dict(requested_pairs=len(table),status=dict(counts),journeys=counts['PASS']*n,nominal_event_evaluations=int(df.get('raised_events',pd.Series(dtype=float)).sum()),sensitivity_rows=len(sens),paired_controls=len(controls),failed_controls=failed,seed=a.seed,input_sha256=hashes,limitations=LIMITS)
    gait.dump(out/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='input_sha256'},indent=2))
    if errors or failed:raise SystemExit(1)

if __name__=='__main__':main()
