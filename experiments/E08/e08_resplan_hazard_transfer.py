"""E08b.4b: paired hazard proxy transfer to ResPlan. Run at project root.
No clinical fall probabilities. Reuses existing E02/E03/E04 models and E08a stress grid.
"""
import argparse, hashlib, itertools, json, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import shape, LineString, box, mapping
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('E02','E03','E04')]
import e02_gait_pilot as gait
import e03_visibility_pilot as vis
import e04_mechanism_pilot as mech
import e04_recovery_pilot as rec
import e08_parameter_stress_pilot as stress
IN=Path('results/E08/resplan_lighting_transfer')
OUT=Path('results/E08/resplan_hazard_transfer')
NAMES=('B0','X9','X11','X9+X11')
LEVELS=(.15,.30,.60)
GRID=list(itertools.product(LEVELS,repeat=2))
EPS=1e-7
LIMIT=('Paired simulated journeys on estimated unfurnished ResPlan geometry. Hypothetical rug, friction, light, circular footprints, visual response and recovery parameters. '
       'Unknown doorway threshold heights not modeled; only rug upward edges. Material grid covers rug and doorway friction; no transition class. '
       'All surfaces have unit impact force proxy (no attenuation); occurrence and impact therefore identical. '
       'Thirteen E08a stress settings use fixed gait/vision draws and change normalized demands/capacity, not actual gait or balance dynamics. '
       'No support bars, no clinical fall probability, measured prices or full compliance. Grid is not a probability distribution. '
       'Excluded and disconnected pairs remain in catalog. Monte Carlo SE is conditional on modeled journeys, not people or homes.')

def need(x,msg):
    if not bool(x):raise ValueError(msg)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,allow_nan=False,indent=2)+'\n');tmp.replace(p)
def key(r):return int(r['plan_id']),round(float(r['radius_m']),2),r['candidate_id']
def close(x,y,msg):need(np.allclose(x,y,rtol=1e-9,atol=1e-8),msg)
def profile_data(c):
    l=c['lighting'];p=Path(l['profile']);need(digest(p)==l['profile_sha256'],'Illumination hash mismatch')
    f=pd.read_csv(p);d=f.distance_m.to_numpy(float);lux=f.active_lux.to_numpy(float);line=shape(c['route']);free=shape(c['free'])
    need(c['units']=='m' and line.is_valid and free.is_valid and free.covers(line) and line.distance(free.boundary)+EPS>=c['radius_m'],'Invalid route')
    need(abs(line.length-c['route_length_m'])<EPS and len(d)>=2 and abs(d[0])<EPS and abs(d[-1]-line.length)<EPS and np.isfinite(d).all() and (np.diff(d)>0).all() and np.isfinite(lux).all() and (lux>=0).all(),'Invalid light profile')
    close(np.array([line.interpolate(float(x)).coords[0] for x in d]),f[['x_m','y_m']].to_numpy(float),'Profile coordinate mismatch')
    need(abs(l['activation_delay_s']-2)<EPS and abs(l['feature_reflectance']-.30)<EPS and l['dark_max_lux']<1e-6,'Lighting assumption changed')
    return line,free,d,lux

def prepare(c,p,z,tr,lat,cap,seed):
    line,free,d,lux=profile_data(c);n=len(tr[0]);need(abs(c['radius_m']-p['radius_m'])<EPS,'Radius mismatch')
    ev=vis.events(dict(c,doorways=[]),line);frames=[]
    for e in ev:
        ob=vis.observations(line,free,e,d,lux);th=vis.thresholds(seed,c['layout'],e['event_id'],n)
        contrast=abs(c['lighting']['feature_reflectance']-vis.PARAMS['floor_reflectance'])/vis.PARAMS['floor_reflectance']
        v=vis.evaluate(tr,e,ob,c['lighting']['activation_delay_s'],p['vision']=='reduced_low_light',th,contrast)
        frames.append(pd.DataFrame(dict(replicate=np.arange(n),height_m=e['height_m'],crossing_step_index=v['crossing_step_index'],unadapted_mfc_mm=v['unadapted_mfc_mm'],timely_detected=v['timely_detected'])))
    f=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(dict(replicate=pd.Series(dtype=int),height_m=pd.Series(dtype=float),crossing_step_index=pd.Series(dtype=int),unadapted_mfc_mm=pd.Series(dtype=float),timely_detected=pd.Series(dtype=bool)))
    con=mech.make_contacts(c,p,z,tr);ep,_,mat=mech.compute(con,f,10.)
    steps=mech.step_records(con,mat);r,k=np.where(con['used']);need(len(lat)==len(cap)==len(r),'Recovery alignment mismatch')
    need(np.array_equal(steps.replicate,r) and np.array_equal(steps.step_index,k),'Step ordering mismatch')
    m=rec.model(steps,lat,cap,np.zeros(len(r),bool));names=steps.surface.to_numpy(str);hard=names=='hard_floor';rug=np.array(['rug' in x.split('+') for x in names]);door=np.array(['door_interface' in x.split('+') for x in names]);need((hard|rug|door).all() and not (hard&(rug|door)).any() and all(set(x.split('+'))<= {'rug','door_interface'} for x in names[~hard]),'Unknown surface class')
    a=dict(rid=r,k=k,n=n,hard=hard,membership=np.column_stack([rug,door,np.zeros(len(r),bool)]),available=steps.available_mu.to_numpy(float),demand=steps.friction_demand.to_numpy(float),fs=rec.PARAMS['friction_scale'],cap=cap,edge=steps.max_clearance_deficit_mm.to_numpy(float)/rec.PARAMS['edge_scale_mm'],lateral=lat/rec.PARAMS['lateral_scale_m'])
    # Recompute nominal recovery bounds, ensuring the same earlier E04b model.
    other=np.maximum(a['edge'],a['lateral']);slip=np.where(hard,np.maximum(0,a['demand']-a['available']),0)
    lo=np.maximum(0,np.maximum(slip/a['fs'],other)-cap);hi=np.maximum(0,np.maximum(np.where(hard,slip,a['demand'])/a['fs'],other)-cap)
    close(lo,m['excess_lower'],'Recovery lower regression');close(hi,m['excess_upper'],'Recovery upper regression')
    a.update(lo=lo,hi=hi,known=slip,unknown=~hard,other=other)
    ends,known=gait.validate_partition(c['surface_segments'],line.length)
    ge=gait.simulate(dict(L=line.length,delay=c['lighting']['activation_delay_s'],ends=ends,known=known,mu=c['material']['hard_floor_static_mu'],d=d,lux=lux),p,z)
    close(ge.travel_time_s,vis.times_at(tr,[line.length])[:,0],'Gait time regression');need(np.array_equal(ge.steps,ep.steps) and np.array_equal(ge.known_floor_contacts,ep.known_floor_contacts),'Gait exposure regression')
    summary=dict(journeys=n,steps=len(r),mean_travel_time_s=float(ge.travel_time_s.mean()),mean_unlit_distance_m=float(ge.unlit_distance_m.mean()),mean_contact_lux=float(ge.mean_contact_lux.mean()),raised_event_evaluations=len(f),timely_event_evaluations=int(f.timely_detected.sum()),mean_known_friction_deficit_steps=float(ep.known_friction_deficit_steps.mean()),mean_clearance_deficit_steps=float(ep.clearance_deficit_steps.mean()),mean_lateral_violation_steps=float(np.bincount(r,weights=lat>0,minlength=n).mean()),mean_occurrence_lower=float((np.bincount(r,weights=lo>0,minlength=n)>0).mean()),mean_occurrence_upper=float((np.bincount(r,weights=hi>0,minlength=n)>0).mean()))
    return a,summary

def evaluate(a,q,st):
    v=stress.evaluate(a,(*q,.30),0.,st)
    if st[0]==stress.BASE:close(v,stress.unc.evaluate(a,(*q,.30),0.),'E05 nominal scenario regression')
    need(np.array_equal(v[:,0],v[:,2]),'Unit impact must equal occurrence')
    return v

def process(records,n,seed,max_steps):
    by=defaultdict(dict)
    for c in records:
        rad=c['radius_m'];name=c['intervention'];need(name in NAMES and name not in by[rad],'Duplicate candidate');by[rad][name]=c
    lay=records[0]['layout'];pid=records[0]['plan_id'];z=gait.draws(seed,lay,n,max_steps);scores=[];pairs=[];summaries=[];checks=0
    for pn,p in gait.PROFILES.items():
        rad=p['radius_m']
        if rad not in by:continue
        b=by[rad];need(set(b)==set(NAMES),'Incomplete factorial');base=b['B0'];line,free,_,_=profile_data(base)
        tr=vis.trajectory(p,z,line.length);r,k=np.where(tr[2]>0);xy,normal,_=rec.geometry(line,free,rad,tr[1][r,k],[])
        zlat,zcap=rec.random_fields(seed,lay,r,k,max_steps);lat,_=rec.lateral_deficit(free,rad,xy,normal,zlat,1.);cap=gait.lognormal(zcap,rec.PARAMS[p['balance']+'_capacity_mean'],rec.PARAMS['capacity_cv'])
        arrays={}
        for name in NAMES:
            c=b[name];need(c['route']==base['route'] and c['free']==base['free'] and c['lighting']['installation_sources']==base['lighting']['installation_sources'],'Geometry or installation changed')
            need(c['floor_features']==(base['floor_features'] if name in ('B0','X9') else []) and abs(c['material']['hard_floor_static_mu']-(.6 if name in ('X9','X9+X11') else .3))<EPS,'Factorial assignment changed')
            other=b['B0' if name in ('B0','X9') else 'X11'];need(c['lighting']['profile_sha256']==other['lighting']['profile_sha256'],'Friction changed optics')
            a,s=prepare(c,p,z,tr,lat,cap,seed);arrays[name]=a;summaries.append(dict(plan_id=pid,layout=lay,profile=pn,radius_m=rad,intervention=name,candidate_id=c['candidate_id'],**s))
        for st in stress.STRESS:
            for q in GRID:
                sc='rug_%02d_door_%02d'%tuple(round(100*x) for x in q)
                v={name:evaluate(a,q,st) for name,a in arrays.items()}
                if st[0]==stress.BASE:checks+=4
                # Higher hard-floor friction cannot worsen the model when geometry/optics are identical.
                for low,high in [('B0','X9'),('X11','X9+X11')]:need((v[high]<=v[low]+1e-9).all(),'Friction monotonicity failure')
                for name in NAMES:
                    avg=v[name].mean(axis=0);scores.append(dict(plan_id=pid,layout=lay,profile=pn,radius_m=rad,intervention=name,candidate_id=b[name]['candidate_id'],stress=st[0],material_scenario=sc,rug_mu=q[0],door_mu=q[1],replicates=n,occurrence=float(avg[0]),severity=float(avg[1]),impact=float(avg[2])))
                delta=v['X11']-v['X9+X11'];interaction=v['X9']+v['X11']-v['B0']-v['X9+X11'];pairs.append(dict(plan_id=pid,layout=lay,profile=pn,radius_m=rad,stress=st[0],material_scenario=sc,replicates=n,impact_loss_without_flooring=float(delta[:,2].mean()),severity_loss_without_flooring=float(delta[:,1].mean()),positive_loss_episodes=int((delta[:,2]>0).sum()),paired_impact_mc_se=float(delta[:,2].std(ddof=1)/np.sqrt(n)) if n>1 else 0.,impact_interaction=float(interaction[:,2].mean()),severity_interaction=float(interaction[:,1].mean())))
    return dict(scores=scores,pairs=pairs,summaries=summaries,nominal_checks=checks)

def self_test():
    with tempfile.TemporaryDirectory() as td:
        td=Path(td);line=LineString([(1,1),(5,1)]);free=box(0,0,6,3);rug=box(1.3,.7,1.9,1.3);records=[]
        for mode in ('existing','removed'):
            path=td/f'{mode}.csv';d=np.linspace(0,4,41);pd.DataFrame(dict(distance_m=d,x_m=d+1,y_m=np.ones(len(d)),active_lux=np.ones(len(d)))).to_csv(path,index=False)
            for name in (('B0','X9') if mode=='existing' else ('X11','X9+X11')):
                mu=.6 if name in ('X9','X9+X11') else .3
                cuts=[(0,.3,'hard_floor'),(.3,.9,'rug'),(.9,2,'hard_floor'),(2,2.2,'door_interface'),(2.2,4,'hard_floor')] if mode=='existing' else [(0,2,'hard_floor'),(2,2.2,'door_interface'),(2.2,4,'hard_floor')]
                records.append(dict(plan_id=1,layout='resplan_1',radius_m=.2,units='m',route=mapping(line),free=mapping(free),route_length_m=4.,candidate_id=name,intervention=name,floor_features=[dict(name='rug_proxy',footprint=mapping(rug),z_max_m=.012)] if mode=='existing' else [],surface_segments=[dict(start_m=a,end_m=b,length_m=b-a,surface=s) for a,b,s in cuts],material={'hard_floor_static_mu':mu},lighting=dict(profile=str(path),profile_sha256=digest(path),activation_delay_s=2.,feature_reflectance=.30,dark_max_lux=0.,installation_sources=[])))
        q=process(records,24,2030,256);need(len(q['summaries'])==20 and len(q['scores'])==20*117 and len(q['pairs'])==5*117 and q['nominal_checks']==20*9,'Self-test coverage')
        need(all(x['positive_loss_episodes']>=0 for x in q['pairs']),'Invalid paired counts')
    print('[PASS] Full synthetic factorial transfer, E02 gait, E03 visibility, E04 recovery, E05 nominal regression, 117 scenarios, paired controls')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=IN);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--seed',type=int,default=2030);p.add_argument('--replicates',type=int,default=1000);p.add_argument('--max-steps',type=int,default=256);p.add_argument('--limit',type=int);p.add_argument('--resume',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return
    need(1<a.replicates and a.replicates*a.max_steps<=5_000_000,'Invalid sample size')
    inp=a.input/'illuminated_candidate_routes.jsonl';cat=a.input/'lighting_verification.csv';summary=a.input/'summary.json'
    allrows=pd.read_csv(cat).to_dict('records');records=[json.loads(x) for x in inp.read_text().splitlines() if x.strip()];ids=list(dict.fromkeys(int(r['plan_id']) for r in allrows));need(len(ids)==read(summary)['selected_plans'],'Plan coverage mismatch')
    if a.limit is not None:need(1<=a.limit<=len(ids),'Invalid limit');ids=ids[:a.limit]
    allrows=[r for r in allrows if int(r['plan_id']) in ids];records=[r for r in records if r['plan_id'] in ids];need(len(allrows)==12*len(ids) and len({key(r) for r in allrows})==len(allrows),'Catalog coverage');need(len({key(r) for r in records})==len(records) and {key(r) for r in records}=={key(r) for r in allrows if r['status']=='PASS'},'Record coverage')
    by=defaultdict(list)
    for r in records:by[r['plan_id']].append(r)
    manifest=dict(ids=ids,seed=a.seed,replicates=a.replicates,max_steps=a.max_steps,inputs={str(x):digest(x) for x in (inp,cat,summary,a.input/'manifest.json')},code={str(Path(m.__file__)):digest(m.__file__) for m in (gait,vis,mech,rec,stress,stress.unc)},script_sha256=digest(__file__),stress=stress.STRESS,material_grid=GRID,profiles=gait.PROFILES,limitations=LIMIT);manifest=json.loads(json.dumps(manifest))
    out=a.output;out.mkdir(parents=True,exist_ok=True);mf=out/'manifest.json'
    if mf.exists():need(a.resume and read(mf)==manifest,'Existing output: resume identical inputs or new path')
    else:need(not a.resume,'Missing resume manifest');write(mf,manifest)
    summaries=[];scores=[];pairs=[];checks=0;errors=[];catalog=[]
    for pid in ids:
        cp=out/'checkpoints'/f'{pid}.json';recs=by[pid];q=None;err=''
        if recs:
            try:
                lc=a.input/'plans'/str(pid)/'checkpoint.json';l=read(lc);need({key(x) for x in l['records']}=={key(x) for x in recs},'Lighting checkpoint coverage mismatch')
                need({key(x):x for x in l['records']}=={key(x):x for x in recs},'Lighting checkpoint content mismatch')
                provenance={str(lc):digest(lc),**l['source_hashes'],**l['files']}
                for path,h in provenance.items():need(digest(path)==h,'Source artifact changed: '+path)
                if cp.exists():
                    q=read(cp);need(q['provenance']==provenance,'Checkpoint provenance changed')
                else:
                    q=process(recs,a.replicates,a.seed,a.max_steps);q['provenance']=provenance;write(cp,q)
                need(len(q['scores'])==len(q['summaries'])*117 and len(q['pairs'])*4==len(q['scores']) and q['nominal_checks']==len(q['summaries'])*9,'Checkpoint result coverage')
                summaries.extend(q['summaries']);scores.extend(q['scores']);pairs.extend(q['pairs']);checks+=q['nominal_checks']
            except Exception as e:err=repr(e);errors.append(dict(plan_id=pid,error=err));q=None
        for row in [r for r in allrows if int(r['plan_id'])==pid]:
            for pn,pr in gait.PROFILES.items():
                if abs(pr['radius_m']-float(row['radius_m']))>EPS:continue
                status=row['status'] if row['status']!='PASS' else ('PASS' if q is not None else 'HAZARD_FAILED')
                catalog.append(dict(plan_id=pid,profile=pn,radius_m=row['radius_m'],candidate_id=row['candidate_id'],intervention=row['intervention'],status=status))
        print(pid,'PASS' if q else ('FAIL '+err if err else 'EXCLUDED'),len(q['summaries']) if q else 0,flush=True)
    df=pd.DataFrame(catalog);need(len(df)==28*len(ids) and not df.duplicated(['plan_id','profile','candidate_id']).any(),'Final coverage mismatch');need((df.status=='PASS').sum()==len(summaries),'Pass count mismatch')
    for name,data in [('profile_catalog',catalog),('hazard_summary',summaries),('scenario_scores',scores),('paired_scenarios',pairs)]:pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
    pd.DataFrame(errors,columns=['plan_id','error']).to_csv(out/'errors.csv',index=False)
    env=[]
    if pairs:
        for (pid,pn),g in pd.DataFrame(pairs).groupby(['plan_id','profile']):
            nom=g[g.stress==stress.BASE];env.append(dict(plan_id=int(pid),profile=pn,scenarios=len(g),nominal_max_impact_loss=float(nom.impact_loss_without_flooring.max()),max_impact_loss=float(g.impact_loss_without_flooring.max()),max_severity_loss=float(g.severity_loss_without_flooring.max()),scenarios_with_impact_loss=int((g.impact_loss_without_flooring>1e-9).sum()),scenarios_with_severity_loss=int((g.severity_loss_without_flooring>1e-9).sum())))
    pd.DataFrame(env).to_csv(out/'pair_envelopes.csv',index=False)
    report=dict(selected_plans=len(ids),passed_plans=len({r['plan_id'] for r in summaries}),requested_profile_candidates=len(df),status=dict(Counter(df.status)),journeys=len(summaries)*a.replicates,seed=a.seed,replicates=a.replicates,stress_settings=13,material_scenarios=9,scenario_scores=len(scores),paired_scenarios=len(pairs),nominal_regression_checks=checks,unique_plan_profile_pairs=len(env),pairs_with_nominal_impact_loss=sum(x['nominal_max_impact_loss']>1e-9 for x in env),pairs_with_stressed_impact_loss=sum(x['max_impact_loss']>1e-9 for x in env),pairs_with_stressed_severity_loss=sum(x['max_severity_loss']>1e-9 for x in env),max_impact_loss=max((x['max_impact_loss'] for x in env),default=None),errors=len(errors),limitations=LIMIT)
    write(out/'summary.json',report);print(json.dumps(report,indent=2),flush=True)
    if errors:raise SystemExit(1)
if __name__=='__main__':main()
