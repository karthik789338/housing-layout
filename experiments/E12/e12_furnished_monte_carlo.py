#!/usr/bin/env python3
"""SafeRetrofit E12: spatial journey Monte Carlo, conditional hazard proxies only.
Uses frozen development distributions; no test refitting. Not clinical risk or injury cost.
Run from repository root; resumable per-house chunks with immutable input/config hashes.
"""
import argparse, csv, gzip, hashlib, json, math, os, multiprocessing
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

E11=Path('results/E11/furnished_retrofit')
E10=Path('results/E10')
MODELS=('legacy_input_reference','empirical_marginals','validation_selected','joint_cycles')
MUS=np.array([0.,.15,.30,.45,.60,.80])
# These are sensitivity scenarios, not calibrated patient types or severity ranks.
# id, age, condition, radius, speed multiplier, stride multiplier, relative elevation shift mm, reduced vision, reduced balance
PROFILES=[('older_comfortable','Older','C',.2,1.,1.,0.,False,False),('older_slow','Older','S',.2,1.,1.,0.,False,False),('low_clearance_scenario','Older','S',.2,1.,1.,-5.,False,False),('reduced_vision_scenario','Older','S',.2,1.,1.,0.,True,False),('reduced_balance_scenario','Older','S',.2,1.,1.,0.,False,True),('cane_scenario','Older','S',.25,.75,.85,0.,False,False),('walker_scenario','Older','S',.35,.60,.70,0.,False,False)]
# angle, limb fraction, height factor, response delay, correction allowance, unknown material friction,
# relative elevation offset, visual threshold multiplier, hypothetical support bonus, attenuation credit
SCENARIOS={
 'A_horizontal':(0.,.12,.9,.10,.20,.60,3.,.8,0.,0.),
 'B_inclined':(45.,.16,1.0,.20,.10,.30,0.,1.,.03,1.),
 'C_vertical':(90.,.20,1.1,.35,.05,.15,-3.,1.2,.06,.5),
}
LIMIT='Development-only empirical inputs; conditional proxies, not actual contact/slip/fall probabilities. Static-relative marker elevation is not sole clearance. Legacy input comparator is not exact V1 replay. Hypothetical impairment, visibility, support, surface, geometry, recovery and attenuation scenarios. Contact velocities drawn independently from conditional crossing bank, not predicted collision events. Piecewise linear friction interpolation and nearest available crossing level; no observed collision calibration. Central-swing minimum applied as an encounter proxy, not reconstructed swing phase. Joint model retains one participant per journey; marginal models use pooled stepwise samples. Fixed gait progression, no turn dynamics, direct lighting, no visual line-of-sight test. Attenuation-weighted exceedance index is not measured force or injury. No annual injury cost. No code certification.'
COLS={'speed':'pelvis_speed_mps','stride':'stride_m','clear':'MT1_central_swing_min_static_relative_mm','demand':'early_peak_mu_50N'}
METRICS=['slip_contact_fraction','slip_any','slip_mean_deficit','trip_proxy_any','trip_proxy_count','correction_any','correction_excess_m','pitch_disturbance_radps','combined_exposure_any','attenuation_weighted_exceedance_index','dark_distance_m','mean_contact_lux','friction_transition_mean','travel_time_s']

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text())
def dump(p,obj):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.part');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def seedfor(*v):return int.from_bytes(hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).digest()[:8],'little')
def participant_weights(d):
    w=1/d.groupby('subject').subject.transform('size').to_numpy(float);return w/w.sum()
def invcdf(x,w,u):
    order=np.argsort(x); c=np.cumsum(w[order]);c[-1]=1.;return x[order][np.searchsorted(c,u,side='left')]
def lognorm(u,m,cv):
    s=math.sqrt(math.log1p(cv*cv));return np.exp(math.log(m)-s*s/2+s*stats.norm.ppf(u))
def mask_at(x,intervals):
    r=np.zeros(np.shape(x),bool)
    for a,b in intervals:
        r |= (x>=a-1e-9)&(x<=b+1e-9)
    return r

def group(d,age,cond):return d.loc[(d.age_group==age)&(d.condition==cond)]

class Banks:
    def __init__(self,contacts,cycles,fits,best,impact):
        self.contacts=contacts;self.cycles=cycles;self.fits={(r['source'],r['age_group'],r['condition'],r['feature'],r['model']):r['parameters'] for r in fits};self.best={(r.source,r.age_group,r.condition,r.feature):r.model for r in best.itertuples()};self.impact=impact
        self.impact_lookup={}
        for (age,cond,angle,frac,level),z in impact.groupby(['age_group','condition','surface_angle_deg','limb_mass_fraction','relative_level_mm']):
            # Each crossing must have all six friction cases. Weight participants equally.
            ix=['crossing_id','subject']; tables=[]
            for col in ['com_delta_vx_mps','rest_body_delta_pitch_radps','leg_length_m']:
                p=z.pivot(index=ix,columns='mu',values=col).reindex(columns=MUS)
                require(p.notna().all().all(),'incomplete impact factorial');tables.append(p)
            require(all(t.index.equals(tables[0].index) for t in tables),'impact alignment')
            index=tables[0].index.to_frame(index=False); w=participant_weights(index); cw=np.cumsum(w);cw[-1]=1.
            self.impact_lookup[(age,cond,float(angle),float(frac),float(level))]=(cw,np.stack([p.to_numpy(float) for p in tables],axis=-1))
        require(bool(self.impact_lookup),'empty impact bank')
    @lru_cache(maxsize=128)
    def quantile_table(self,source,age,cond,col,model):
        q=(np.arange(4096)+.5)/4096
        key=(source,age,cond,col);name='empirical' if model=='empirical_marginals' else self.best[key]
        p=self.fits[key+(name,)]
        if name=='empirical':v=invcdf(np.array(p['values']),np.array(p['weights']),q)
        elif name=='normal':v=stats.norm.ppf(q,**p)
        elif name=='lognormal':v=stats.lognorm.ppf(q,**p)
        elif name=='gamma_moments':v=stats.gamma.ppf(q,**p)
        else:raise ValueError('unknown distribution '+name)
        require(np.isfinite(v).all(),'nonfinite quantile');return v
    def gait(self,profile,model,u):
        _,age,cond,rad,sp,st,cl,vision,balance=profile
        if model=='legacy_input_reference':
            # Use previous V1 reference gait moments, with the same declared profile modifications as other models.
            speed=lognorm(u[0],.75,.0052);stride=lognorm(u[1],.95,.0099);clear=lognorm(u[2],18.1,.231);demand=lognorm(u[3],.18,.20)
        elif model=='joint_cycles':
            d=group(self.cycles,age,cond);require(len(d)>0,'empty joint group');subjects=sorted(d.subject.unique());chosen=np.minimum((u[0,:,0]*len(subjects)).astype(int),len(subjects)-1);a=np.empty((*u[0].shape,4))
            # Choose one equally weighted participant per journey; preserve within-participant cycles.
            for j,subject in enumerate(subjects):
                take=chosen==j;z=d[d.subject==subject][[COLS[k] for k in ('speed','stride','clear','demand')]].to_numpy(float)
                ix=np.minimum((u[1,take,:]*len(z)).astype(int),len(z)-1);a[take]=z[ix]
            speed,stride,clear,demand=[a[...,k] for k in range(4)]
        else:
            a=[]
            for k,name in enumerate(('speed','stride','clear','demand')):
                source='contacts' if name=='demand' else 'cycles';v=self.quantile_table(source,age,cond,COLS[name],model);a.append(v[np.minimum((u[k]*len(v)).astype(int),len(v)-1)])
            speed,stride,clear,demand=a
        # Numerical bounds, counted explicitly, not estimates of anatomical limits.
        clipped=int(np.count_nonzero(speed*sp<.15)+np.count_nonzero(stride*st<.25))
        speed=np.maximum(speed*sp,.15);stride=np.maximum(stride*st,.25);clear=clear+cl
        length=stride/2;ends=np.cumsum(length,axis=1);times=np.cumsum(length/speed,axis=1)
        return dict(speed=speed,length=length,ends=ends,times=times,clear=clear,demand=demand,clipped=clipped)
    def impact_draw(self,age,cond,angle,frac,height,u,mu):
        keys=[k for k in self.impact_lookup if k[:4]==(age,cond,angle,frac)]
        require(bool(keys),'no matching conditional impacts');k=min(keys,key=lambda k:abs(k[4]-height));cdf,a=self.impact_lookup[k];i=np.searchsorted(cdf,u,side='left');m=np.clip(mu,0,.8);j=np.clip(np.searchsorted(MUS,m,side='right')-1,0,len(MUS)-2);alpha=(m-MUS[j])/(MUS[j+1]-MUS[j]);result=a[i,j,:]*(1-alpha[:,None])+a[i,j+1,:]*alpha[:,None]
        return result, float(k[4]), int(abs(k[4]-height)>1e-9)

@lru_cache(maxsize=512)
def optical(path):
    p=readj(path);d=np.array(p['distance_m'],float);v=np.array(p['lux_per_lumen_per_source'],float);require(len(d)>=2 and np.all(np.diff(d)>0) and np.isfinite(v).all() and (v>=0).all(),'invalid light profile');return d,v

def environment(r):
    L=float(r['route_length_m']);d,unit=optical(r['lighting']['profile']);require(abs(d[-1]-L)<1e-5,'light/route distance mismatch');lux=unit*float(r['lighting']['flux_per_source_lm']);
    events=[];unknown=[]
    for f in r['door_crossings']:
        ints=f['intervals_m'];unknown.extend(ints)
        for i,(a,b) in enumerate(ints):events.append((float(a),float(f['threshold_height_m'])*1000,'door:'+f['id']+':'+str(i),'threshold'))
    for i,(a,b) in enumerate(r['rug_intervals_m']):events.append((float(a),float(r['rug_height_m'])*1000,'rug:'+str(i),'rug'));unknown.append((a,b))
    for f in r['low_features']:
        for i,(a,b) in enumerate(f['intervals_m']):events.append((float(a),float(f['height_m'])*1000,'low:'+f['id']+':'+str(i),'low'));unknown.append((a,b))
    events=[e for e in events if e[1]>0 and 0<=e[0]<L]
    for ints in (unknown,r['floor_upgrade_intervals_m'],r['bathroom_intervals_m']):
        require(all(0<=a<=b<=L+1e-5 for a,b in ints),'interval out of route')
    return dict(L=L,d=d,lux=lux,events=events,unknown=unknown,floor=r['floor_upgrade_intervals_m'],bath=r['bathroom_intervals_m'],mu=float(r['floor_mu']),base=float(r['unmodified_floor_mu']),bathmu=float(r['bathroom_mu']),delay=float(r['lighting']['activation_delay_s']),contrast={'none':0.,'moderate':.5,'high':5/6}[r['lighting']['contrast']],supports=r['grab_supports'],atten=float(r['impact_attenuation']))

def available(env,x,unknown_mu,include_unknown=True):
    floor=mask_at(x,env['floor']);bath=mask_at(x,env['bath']);mu=np.where(floor,env['mu'],env['base']);mu=np.where(bath&floor,env['bathmu'],mu)
    if include_unknown:mu=np.where(mask_at(x,env['unknown']),unknown_mu,mu)
    return mu

def timing(g,L):
    # Retain only steps actually used. The last step is truncated at the goal.
    require((g['ends'][:,-1]>=L).all(),'step cap exhausted')
    k=int(np.max(np.sum(g['ends']<L,axis=1)))+1;end=np.minimum(g['ends'][:,:k],L);start=np.column_stack((np.zeros(len(end)),end[:,:-1]));dist=end-start;used=dist>1e-12;sp=g['speed'][:,:k];dt=dist/sp;t=np.cumsum(dt,axis=1);t0=t-dt
    return end,start,dist,used,sp,t,t0,k

def evaluate(env,g,profile,scenario,banks,seed,pair,n):
    angle,frac,hfactor,delay,allow,unknown_mu,offset,visual_scale,bonus,atten_credit=SCENARIOS[scenario]
    _,age,cond,rad,_,_,_,vision,balance=profile
    if balance:delay=min(.50,delay+.10);allow*=.6
    end,start,dist,used,speed,t,t0,k=timing(g,env['L']);mid=(end+start)/2
    mu=available(env,mid,unknown_mu);deficit=np.maximum(g['demand'][:,:k]-mu,0)*used;slip=deficit>0;count=used.sum(axis=1)
    dark=np.minimum(dist,np.maximum(0,env['delay']-t0)*speed).sum(axis=1)
    light=np.where(t>=env['delay'],np.interp(end,env['d'],env['lux']),0.)
    trans=(np.abs(np.diff(mu,axis=1))*used[:,1:]).sum(axis=1)/np.maximum(count-1,1)
    tripcount=np.zeros(n);corr_count=np.zeros(n);excess=np.zeros(n);pitch=np.zeros(n);attenindex=np.zeros(n);mapped=0;outside=0
    for pos,height,eid,kind in env['events']:
        i=np.minimum(np.sum(end<pos,axis=1),k-1);ix=np.arange(n);entry=t0[ix,i]+(pos-start[ix,i])/speed[ix,i]
        # Stable event-specific common random numbers, independent of candidate design and model.
        rng=np.random.default_rng(seedfor(seed,pair,profile[0],eid));u=rng.random((3,n));u=np.clip(u,1e-9,1-1e-9)
        # Evaluate three approach distances. No geometric visual LOS claim.
        maxcue=np.zeros(n)
        for look in (.5,1.,2.):
            s=max(0.,pos-look);j=np.minimum(np.sum(end<s,axis=1),k-1);obs=t0[ix,j]+(s-start[ix,j])/speed[ix,j];lead=entry-obs
            E=np.interp(s,env['d'],env['lux'])*(obs>=env['delay']);theta=math.atan2(height/1000.,math.hypot(pos-s,1.5));half=math.radians(10/60)
            cue=E/(E+(5. if vision else 1.))*theta/(theta+half)*(.25+.75*env['contrast']);maxcue=np.maximum(maxcue,np.where(lead>=.5,cue,0.))
        threshold=.15*np.exp(math.sqrt(math.log1p(.25**2))*stats.norm.ppf(u[0]))*visual_scale
        timely=maxcue>=threshold;relative=g['clear'][ix,i]+offset+10*timely
        contact=relative<height;tripcount+=contact
        if not contact.any():continue
        # For a hypothetical horizontal/inclined threshold contact assume adjacent floor finish;
        # for rugs, low objects and vertical faces use the explicit unknown-material scenario.
        cmu=available(env,np.full(n,min(env['L'],pos+1e-5)),unknown_mu,False) if kind=='threshold' and angle<90 else np.full(n,unknown_mu)
        impacts,level,approx=banks.impact_draw(age,cond,angle,frac,height,u[1],cmu);mapped+=approx;outside+=int(height>20 or height<0)
        w=np.sqrt(9.81/(hfactor*impacts[:,2]));shift=np.abs(impacts[:,0]/w*np.exp(w*delay))
        # Support bonus is an explicitly hypothetical sensitivity, not proven grab-bar reach.
        support=any(s['route_distance_m']<=.6 and abs(s['route_arc_m']-pos)<=.6 for s in env['supports']);capacity=allow+(bonus if support else 0.)
        ex=np.maximum(shift-capacity,0)*contact;flag=ex>1e-12;corr_count+=flag;excess+=ex;pitch+=np.abs(impacts[:,1])*contact
        # Separate heuristic severity index. Never scale capture distance or imply force calibration.
        a=env['atten']*atten_credit if bool(mask_at(np.array([pos]),env['floor'])[0]) else 0.
        attenindex+=flag*(1-a)
    vals=dict(slip_contact_fraction=slip.sum(axis=1)/count,slip_any=slip.any(axis=1),slip_mean_deficit=deficit.sum(axis=1)/count,trip_proxy_any=tripcount>0,trip_proxy_count=tripcount,correction_any=corr_count>0,correction_excess_m=excess,pitch_disturbance_radps=pitch,combined_exposure_any=slip.any(axis=1)|(corr_count>0),attenuation_weighted_exceedance_index=attenindex,dark_distance_m=dark,mean_contact_lux=(light*used).sum(axis=1)/count,friction_transition_mean=trans,travel_time_s=t[:,-1])
    out={k:float(np.mean(v)) for k,v in vals.items()};out['combined_mc_se']=float(np.std(vals['combined_exposure_any'].astype(float),ddof=1)/math.sqrt(n));out['correction_mc_se_m']=float(np.std(excess,ddof=1)/math.sqrt(n));out['relative_level_approximations']=mapped;out['out_of_20mm_proxy_events']=outside;out['modeled_raised_events']=len(env['events']);out['precomputed_step_draw_clips']=g['clipped'];return out

def selftest():
    assert np.allclose(invcdf(np.array([1,2]),np.array([.5,.5]),np.array([.1,.9])),[1,2]);assert mask_at(np.array([.2,1.,2.]),[(0,.5),(1.5,2.)]).tolist()==[True,False,True]
    # Synthetic complete conditional bank and one route with/without an edge.
    rows=[]
    for angle,frac,*_ in SCENARIOS.values():
        for mu in MUS:rows.append(dict(age_group='Older',condition='S',surface_angle_deg=angle,limb_mass_fraction=frac,relative_level_mm=12.,crossing_id=1,subject=1,mu=mu,com_delta_vx_mps=-mu*.2,rest_body_delta_pitch_radps=mu,leg_length_m=.9))
    b=Banks(pd.DataFrame(),pd.DataFrame(),[],pd.DataFrame(columns=['source','age_group','condition','feature','model']),pd.DataFrame(rows));n=8;g=dict(speed=np.ones((n,32)),length=np.full((n,32),.5),ends=np.tile(np.arange(1,33)*.5,(n,1)),times=np.tile(np.arange(1,33)*.5,(n,1)),clear=np.zeros((n,32)),demand=np.full((n,32),.3),clipped=0)
    e=dict(L=2.,d=np.array([0.,2.]),lux=np.array([1.,1.]),events=[],unknown=[],floor=[(0,2)],bath=[],mu=.15,base=.3,bathmu=.3,delay=2.,contrast=0.,supports=[],atten=0.)
    p=PROFILES[1];r=evaluate(e,g,p,'B_inclined',b,2035,'test',n);assert r['slip_any']==1 and r['trip_proxy_any']==0 and r['dark_distance_m']==2
    r=evaluate(dict(e,mu=.6,events=[(1.,12.,'door:1','threshold')]),g,p,'B_inclined',b,2035,'test',n);assert r['slip_any']==0 and r['trip_proxy_any']==1 and r['pitch_disturbance_radps']>0
    a,lev,approx=b.impact_draw('Older','S',45.,.16,11.,np.array([.2,.8]),np.array([.225,.60]));assert np.allclose(a[:,0],[-.045,-.12]) and lev==12 and approx==1
    b.cycles=pd.DataFrame([dict(age_group='Older',condition='S',subject=j,**{COLS['speed']:float(j),COLS['stride']:1.,COLS['clear']:12.,COLS['demand']:.3}) for j in (1,2)])
    z=b.gait(PROFILES[1],'joint_cycles',np.random.default_rng(3).uniform(.01,.99,(4,8,32)));assert np.all(z['speed']==z['speed'][:,0:1])
    print('[PASS] weighted resampling, interval assignment, spatial slip, zero-edge control, conditional impact interpolation, activation timing')


_BANKS=None
def run_house(task):
    out,n,seed,pid,rows=task
    banks=_BANKS
    dst=out/'houses'/f'{pid}.csv.gz';ck=out/'houses'/f'{pid}.json';want=sum(sum(abs(p[3]-r['radius_m'])<1e-8 for p in PROFILES)*len(MODELS)*len(SCENARIOS) for r in rows)
    if ck.exists():
        s=readj(ck);require(s['rows']==want and sha(dst)==s['sha256'],'checkpoint mismatch');print(pid,'resumed',want,flush=True);return s
    groups=defaultdict(list)
    for r in rows:groups[(r['bed_id'],r['toilet_id'])].append(r)
    temp=dst.with_suffix('.gz.part');written=0;fields=None;summary=defaultdict(lambda:np.zeros(len(METRICS)+1));
    with gzip.open(temp,'wt',newline='') as f:
        writer=None
        for pair,rr in sorted(groups.items()):
            # Draw once per profile and pair, reuse across all candidate designs and scenarios.
            gaits={};max_steps=max(16,int(math.ceil(max(r['route_length_m'] for r in rr)/.125))+2)
            for p in PROFILES:
                if not any(abs(p[3]-r['radius_m'])<1e-8 for r in rr):continue
                rng=np.random.default_rng(seedfor(seed,pid,pair,p[0]));u=np.clip(rng.random((4,n,max_steps)),1e-9,1-1e-9)
                for model in MODELS:gaits[p[0],model]=banks.gait(p,model,u)
            for r in rr:
                env=environment(r)
                for p in PROFILES:
                    if abs(p[3]-r['radius_m'])>1e-8:continue
                    for model in MODELS:
                        g=gaits[p[0],model]
                        for scenario in SCENARIOS:
                            v=evaluate(env,g,p,scenario,banks,seed,(pid,pair),n);rec=dict(house_index=pid,bed_id=pair[0],toilet_id=pair[1],candidate_id=r['candidate_id'],radius_m=r['radius_m'],baseline=r['baseline'],profile=p[0],model=model,scenario=scenario,replicates=n,**v)
                            if writer is None:writer=csv.DictWriter(f,fieldnames=list(rec));writer.writeheader()
                            writer.writerow(rec);written+=1
                            key=(p[0],model,scenario,bool(r['baseline']));summary[key]+=np.array([1]+[v[k] for k in METRICS])
    require(written==want,'house output incomplete');os.replace(temp,dst)
    s=dict(house_index=pid,rows=written,sha256=sha(dst),aggregates=[dict(profile=k[0],model=k[1],scenario=k[2],baseline=k[3],count=int(v[0]),**{m:float(x) for m,x in zip(METRICS,v[1:])}) for k,v in summary.items()]);dump(ck,s);print(pid,'completed',written,flush=True);return s

def run(out,n,seed,workers):
    require(workers>=1,'workers must be >=1')
    require(n>=32,'replicates must be >=32');es=readj(E11/'summary.json');require(es['requested']==sum(es['status'].values()),'E11 incomplete');em=readj(E11/'manifest.json');
    for k in ('inputs','geometry_inputs'):
        for p,h in em[k].items():require(sha(p)==h,'E11 provenance changed: '+p)
    dist=E10/'empirical_distribution_pilot';dev=E10/'empirical_gait_development';haz=E10/'hazard_model';freeze=E10/'empirical_test_evaluation'/'frozen_manifest.json';fm=readj(freeze)
    for p,h in fm['inputs'].items():require(sha(p)==h,'frozen distribution input changed: '+p)
    hm=readj(haz/'manifest.json')
    for p,h in hm['sources'].items():require(sha(p)==h,'E10 source changed: '+p)
    paths=[E11/'manifest.json',E11/'summary.json',E11/'candidate_catalog.csv',E11/'candidates.jsonl',freeze,dist/'development_fits.json',dist/'validation_best_models.csv',dist/'development_joint_cycle_bank.csv',dev/'contacts.csv',dev/'participant_split.csv',haz/'manifest.json',haz/'conditional_impact_bank.csv.gz',Path(__file__)]
    # Profile JSON hashes are frozen for restart; no silent edits between runs.
    paths+=sorted((E11/'profiles').glob('*.json'))
    manifest=dict(inputs={str(p):sha(p) for p in paths},replicates=n,seed=seed,models=list(MODELS),profiles=[list(p) for p in PROFILES],scenarios={k:list(v) for k,v in SCENARIOS.items()},limitations=LIMIT)
    out.mkdir(parents=True,exist_ok=True);mp=out/'manifest.json'
    if mp.exists():require(readj(mp)==manifest,'existing run differs; choose a fresh output')
    else:require(not any(out.iterdir()),'output not empty');dump(mp,manifest)
    (out/'houses').mkdir(exist_ok=True)
    c=pd.read_csv(dev/'contacts.csv');cy=pd.read_csv(dist/'development_joint_cycle_bank.csv');impact=pd.read_csv(haz/'conditional_impact_bank.csv.gz');split=pd.read_csv(dev/'participant_split.csv');ids=set(split.loc[split.split=='development','Subject']);require(set(c.subject)<=ids and set(cy.subject)<=ids and set(impact.subject)<=ids,'participant leakage');require(len(c)==1825 and len(impact)==72036,'source count mismatch')
    banks=Banks(c,cy,readj(dist/'development_fits.json'),pd.read_csv(dist/'validation_best_models.csv'),impact)
    cat=pd.read_csv(E11/'candidate_catalog.csv');passed=cat[cat.status=='PASS'];expected=set(zip(passed.candidate_id,passed.radius_m));require(len(expected)==es['status']['PASS'],'duplicate E11 pass rows');records=defaultdict(list);seen=set()
    with (E11/'candidates.jsonl').open() as f:
        for line in f:
            r=json.loads(line);key=(r['candidate_id'],r['radius_m']);require(key in expected and key not in seen,'candidate mismatch');seen.add(key);records[int(r['house_index'])].append(r)
    require(seen==expected,'missing PASS records')
    global _BANKS
    _BANKS=banks
    tasks=[(out,n,seed,pid,rows) for pid,rows in sorted(records.items())]
    if workers==1:summaries=[run_house(t) for t in tasks]
    else:
        # Linux AWS fork shares read-only input banks; output chunks are independent.
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
            summaries=list(pool.map(run_house,tasks))
    # Concatenate verified chunks without expanding to an uncompressed million-row file.
    merged=out/'scores.csv.gz';tmp=merged.with_suffix('.gz.part')
    with gzip.open(tmp,'wt',newline='') as f:
        for i,s in enumerate(summaries):
            with gzip.open(out/'houses'/f"{s['house_index']}.csv.gz",'rt') as z:
                header=z.readline();
                if i==0:f.write(header)
                for line in z:f.write(line)
    os.replace(tmp,merged)
    ag=pd.DataFrame([dict(house_index=s['house_index'],**r) for s in summaries for r in s['aggregates']]);keys=['profile','model','scenario','baseline'];cols=['count']+METRICS
    a=ag.groupby(keys,as_index=False)[cols].sum();a[METRICS]=a[METRICS].div(a['count'],axis=0);a.to_csv(out/'model_scenario_means.csv',index=False)
    # House-equal summaries: first average over the available candidate routes within each house.
    ag[METRICS]=ag[METRICS].div(ag['count'],axis=0);ag.groupby(keys,as_index=False)[METRICS].mean().to_csv(out/'house_weighted_means.csv',index=False)
    total=sum(s['rows'] for s in summaries);s=dict(houses=len(summaries),feasible_route_records=len(seen),infeasible_route_records=int(len(cat)-len(seen)),profile_model_scenario_rows=total,replicates_per_row=n,simulated_journey_scenario_evaluations=total*n,models=list(MODELS),profiles=[p[0] for p in PROFILES],scenarios=list(SCENARIOS),scores_sha256=sha(merged),limitations=LIMIT);dump(out/'summary.json',s);print(json.dumps(s,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('results/E12/furnished_monte_carlo'));p.add_argument('--replicates',type=int,default=128);p.add_argument('--seed',type=int,default=2035);p.add_argument('--workers',type=int,default=4);p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest() if a.self_test else run(a.output,a.replicates,a.seed,a.workers)
