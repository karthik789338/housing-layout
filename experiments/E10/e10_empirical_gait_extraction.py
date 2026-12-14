#!/usr/bin/env python3
"""WBDS E10b.3: conservative overground ASCII gait/force extraction.
Not a clinical fall model. All thresholds are explicit pilot QC choices.
"""
import argparse, hashlib, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

FS=300.; MS=150.; G=9.80665
R=re.compile(r'WBDS(\d+)walkO\d+([SCF])\.c3d$', re.I)
SIDES={'R':'FP_RightFoot','L':'FP_LeftFoot'}
PARAMS={'force_hz':FS,'marker_hz':MS,'vertical_axis':'Y','contact_threshold_N':20,
        'early_stance_fraction':.30,'primary_loaded_threshold_N':50,
        'sensitivity_thresholds_N':[20,50,100], 'stance_duration_s':[.25,1.5],
        'peak_force_bodyweight_range':[.5,2.0], 'cop_check_load_bodyweight':.4,
        'cop_median_distance_max_m':.18,'stride_duration_s':[.55,2.5],
        'central_swing_fraction':[.2,.8], 'split_seed':2032,
        'limitations':'ASCII exports, no new filtering; exclude annotated offsets from force analysis; simple plate labels only, no cross-foot shared plates; central-swing static-referenced metatarsal marker elevation is not true sole/toe clearance; thresholds are pilot QC assumptions; healthy barefoot overground walking only.'}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def dump(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')

def table(z,n):
    with z.open(n) as f: return pd.read_csv(f,sep=r'\s+')

def marker(m,name):
    a=m[[name+k for k in 'XYZ']].to_numpy(float)/1000
    a[(~np.isfinite(a)).any(axis=1)|(a==0).all(axis=1)]=np.nan
    return a

def time_check(m,f):
    t=m['Time'].to_numpy(float); ft=f['Time'].to_numpy(float)
    if not np.allclose(t,np.arange(len(t))/MS,rtol=0,atol=.0006):
        raise ValueError('unexpected marker time column')
    if not np.array_equal(ft,np.arange(1,len(ft)+1)):
        raise ValueError('unexpected force frame numbering')
    if abs(len(ft)-2*len(t))>2: raise ValueError('incompatible marker/force lengths')

def plates(x):
    s=str(x).strip().upper()
    if s in ('--','---','NAN',''): return [],'NO_ANNOTATION'
    parts=[p.strip() for p in s.split(',')]
    if not all(re.fullmatch(r'FP[1-5]',p) for p in parts): return [],'AMBIGUOUS_ANNOTATION'
    out=[int(p[-1]) for p in parts]
    if len(set(out))!=len(out): return [],'REPEATED_PLATE'
    return out,'OK'

def runs(mask):
    e=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return list(zip(e[::2],e[1::2]))

def contact(f,m,side,plate,mass):
    force=f[[f'F{k}{plate}' for k in 'xyz']].to_numpy(float)
    if not np.isfinite(force).all(): raise ValueError('nonfinite force')
    fy=force[:,1]; tang=np.linalg.norm(force[:,[0,2]],axis=1)
    if np.max(fy)<.5*mass*G: raise ValueError('no positive loaded contact')
    # Accept one complete contact, not fragments or multi-contact plates.
    events=[(a,b) for a,b in runs(fy>=20) if (b-a)/FS>=.05]
    if len(events)!=1: raise ValueError('ambiguous contact intervals')
    a,b=events[0]; duration=(b-a)/FS
    if a==0 or b==len(fy) or not .25<=duration<=1.5: raise ValueError('incomplete or implausible stance')
    peak=fy[a:b].max()/(mass*G)
    if not .5<=peak<=2.: raise ValueError('peak load outside pilot QC range')
    # Verify annotation against foot markers and COP in the loaded stance.
    use=np.arange(a,b)[fy[a:b]>=.4*mass*G]; ix=np.rint(use*MS/FS).astype(int)
    if len(ix)<5 or ix.max()>=len(m): raise ValueError('insufficient synchronized loaded frames')
    foot=np.stack([marker(m,side+'.'+k)[ix][:,[0,2]] for k in ('Heel','MT1','MT5')])
    cop=f[[f'COPx{plate}',f'COPz{plate}']].to_numpy(float)[use]/1000
    valid=np.isfinite(foot).all(axis=(0,2))&np.isfinite(cop).all(axis=1)
    if valid.sum()<max(5,.8*len(ix)): raise ValueError('missing COP or foot markers')
    err=float(np.median(np.linalg.norm(foot[:,valid].mean(axis=0)-cop[valid],axis=1)))
    if err>.18: raise ValueError('COP not near annotated foot')
    early=np.arange(a,a+max(1,int(np.ceil(.3*(b-a)))))
    d={'side':side,'plate':plate,'contact_s':a/FS,'toeoff_s':b/FS,'stance_s':duration,
       'peak_vertical_bw':float(peak),'cop_median_distance_m':err}
    for threshold in (20,50,100):
        j=early[fy[early]>=threshold]
        d[f'early_peak_mu_{threshold}N']=float(np.max(tang[j]/fy[j])) if len(j)>=3 else np.nan
    j=np.arange(a,b)[fy[a:b]>=50]
    if len(j)<5 or not np.isfinite(d['early_peak_mu_50N']): raise ValueError('insufficient loaded stance')
    q=tang[j]/fy[j]
    d.update(mu_stance_p95_50N=float(np.quantile(q,.95)),mu_stance_mean_50N=float(q.mean()))
    return d

def cycle(m,static,side,c1,c2):
    t0,t1=c1['contact_s'],c2['contact_s']; off=c1['toeoff_s']; dt=t1-t0
    if not .55<=dt<=2.5 or off>=t1: raise ValueError('invalid same-foot cycle timing')
    a,b=np.rint(np.array([t0,t1])*MS).astype(int)
    if b>=len(m): raise ValueError('cycle outside marker frames')
    pel=np.stack([marker(m,k)[[a,b]] for k in ('R.ASIS','L.ASIS','R.PSIS','L.PSIS')]).mean(axis=0)
    motion=pel[1,[0,2]]-pel[0,[0,2]]
    heel=marker(m,side+'.Heel')[[a,b]]
    if not np.isfinite(np.r_[motion,heel.ravel()]).all() or np.linalg.norm(motion)<.1: raise ValueError('invalid pelvis/heel coordinates')
    stride=float((heel[1,[0,2]]-heel[0,[0,2]])@ (motion/np.linalg.norm(motion)))
    if not .2<=stride<=3.: raise ValueError('stride outside pilot QC range')
    swing=t1-off; k0=int(np.ceil((off+.2*swing)*MS)); k1=int(np.floor((off+.8*swing)*MS))+1
    if k1-k0<5 or k1>len(m): raise ValueError('insufficient central swing samples')
    d={'side':side,'start_plate':c1['plate'],'end_plate':c2['plate'],'stride_s':dt,'stride_m':stride,
       'pelvis_speed_mps':float(np.linalg.norm(motion)/dt),'stride_speed_mps':stride/dt,
       'swing_s':swing,'early_peak_mu_50N':c1['early_peak_mu_50N']}
    for name in ('MT1','MT5'):
        y=marker(m,side+'.'+name)[k0:k1,1]; ys=marker(static,side+'.'+name)[:,1]
        if not np.isfinite(y).all() or np.isfinite(ys).sum()<10: raise ValueError('missing central swing/static markers')
        d[f'{name}_central_swing_min_marker_height_mm']=float(y.min()*1000)
        d[f'{name}_central_swing_min_static_relative_mm']=float((y.min()-np.nanmedian(ys))*1000)
    return d

def split_map(meta):
    p=meta[['Subject','AgeGroup']].drop_duplicates(); assert len(p)==42
    assert p.Subject.nunique()==42
    rng=np.random.default_rng(2032); out={}
    for group,counts in [('Young',(14,5,5)),('Older',(10,4,4))]:
        ids=np.sort(p.loc[p.AgeGroup==group,'Subject'].astype(int).to_numpy()); assert len(ids)==sum(counts)
        ids=rng.permutation(ids); a,b,c=counts
        for label,seq in [('development',ids[:a]),('validation',ids[a:a+b]),('test',ids[a+b:])]:
            out.update({int(i):label for i in seq})
    return out

def run(root,out,split,limit):
    if out.exists() and any(out.iterdir()): raise ValueError('output not empty; use new directory')
    out.mkdir(parents=True,exist_ok=True)
    paths=[root/n for n in ('WBDSascii.zip','WBDSc3d.zip','WBDSinfo.xlsx')]
    hashes={p.name:sha(p) for p in paths}
    meta=pd.read_excel(paths[2]);
    with zipfile.ZipFile(paths[1]) as z: names={Path(n).name for n in z.namelist()}
    meta=meta[meta.FileName.isin(names)].copy(); assert not meta.FileName.duplicated().any()
    mapping=split_map(meta)
    pd.DataFrame([{'Subject':i,'split':s} for i,s in sorted(mapping.items())]).to_csv(out/'participant_split.csv',index=False)
    meta=meta[meta.FileName.str.fullmatch(R,na=False)].copy(); assert len(meta)==1641
    meta=meta[meta.Subject.map(mapping)==split].sort_values('FileName')
    if limit: meta=meta.head(limit)
    dump(out/'manifest.json',{'split':split,'limit':limit,'parameters':PARAMS,'source_sha256':hashes,'script_sha256':sha(Path(__file__)),'participants':sorted(int(i) for i in meta.Subject.unique())})
    trials=[]; contacts=[]; cycles=[]; qc=[]
    with zipfile.ZipFile(paths[0]) as z:
        static_cache={}
        for idx,(_,r) in enumerate(meta.iterrows()):
            name=r.FileName; stem=name[:-4]; match=R.fullmatch(name); sid=int(r.Subject)
            key={'subject':sid,'age_group':r.AgeGroup,'condition':match.group(2).upper(),'trial':name}
            tr={**key,'metadata_speed_mps':float(pd.to_numeric(r['GaitSpeed(m/s)'],errors='coerce')),'mass_kg':float(r.Mass),'force_status':'NOT_EVALUATED','contacts':0,'cycles':0}
            trials.append(tr)
            def log(stage,side,plate,reason): qc.append({**key,'stage':stage,'side':side,'plate':plate,'reason':str(reason)})
            if str(r.Notes).strip() not in ('--','---','nan',''):
                tr['force_status']='ANNOTATED_ISSUE'; log('trial','','',r.Notes); continue
            try:
                m=table(z,stem+'mkr.txt'); f=table(z,stem+'grf.txt'); time_check(m,f)
                if not np.isfinite(tr['mass_kg']) or tr['mass_kg']<=0: raise ValueError('invalid mass')
                ann={s:plates(r[col]) for s,col in SIDES.items()}
                shared=set(ann['R'][0])&set(ann['L'][0])
                for side,(ps,status) in ann.items():
                    if status!='OK': log('annotation',side,'',status); continue
                    valid=[]
                    for plate in ps:
                        if plate in shared: log('contact',side,plate,'SHARED_PLATE'); continue
                        try:
                            c=contact(f,m,side,plate,tr['mass_kg']); contacts.append({**key,**c}); valid.append(c); tr['contacts']+=1
                        except (ValueError,KeyError,IndexError) as e: log('contact',side,plate,e)
                    # Require both annotated contacts to be validated. No interpolation of missing events.
                    if len(ps)!=2 or len(valid)!=2: continue
                    try:
                        if str(r.Static1).strip()!='Yes' or str(r.Static2).strip()!='No': raise ValueError('unsupported static assignment')
                        if sid not in static_cache: static_cache[sid]=table(z,f'WBDS{sid:02d}static1.txt')
                        valid.sort(key=lambda c:c['contact_s'])
                        c=cycle(m,static_cache[sid],side,*valid); cycles.append({**key,**c}); tr['cycles']+=1
                    except (ValueError,KeyError,IndexError) as e: log('cycle',side,'',e)
                tr['force_status']='PASS' if tr['contacts'] else 'NO_VALID_CONTACT'
            except (ValueError,KeyError,IndexError,pd.errors.ParserError) as e:
                tr['force_status']='INPUT_REJECTED'; log('trial','','',e)
            if (idx+1)%50==0: print(f'[{idx+1}/{len(meta)}] contacts={len(contacts)} cycles={len(cycles)}',flush=True)
    frames={'trials':pd.DataFrame(trials),'contacts':pd.DataFrame(contacts),'cycles':pd.DataFrame(cycles),'qc':pd.DataFrame(qc)}
    for label,df in frames.items(): df.to_csv(out/(label+'.csv'),index=False)
    for label,cols in [('trials',['metadata_speed_mps']),('contacts',['early_peak_mu_50N','mu_stance_p95_50N']),('cycles',['stride_m','stride_s','pelvis_speed_mps','MT1_central_swing_min_static_relative_mm','MT5_central_swing_min_static_relative_mm'])]:
        d=frames[label]
        if len(d):
            # Participant-level summaries prevent frequent-trial participants from dominating.
            p=d.groupby(['subject','age_group','condition'])[cols].agg(['count','mean','std'])
            p.to_csv(out/(label+'_participant_summary.csv'))
            print('\n',label,'participant-weighted mean:')
            print(d.groupby(['subject','age_group','condition'])[cols].mean().groupby(['age_group','condition']).mean().to_string())
    s={'split':split,'trial_count':len(trials),'participants':int(meta.Subject.nunique()),'contact_count':len(contacts),'cycle_count':len(cycles),'contact_participants':len({c['subject'] for c in contacts}),'cycle_participants':len({c['subject'] for c in cycles}),'trial_status':{str(k):int(v) for k,v in frames['trials'].force_status.value_counts().items()},'qc_records':len(qc),'limitations':PARAMS['limitations']}
    dump(out/'summary.json',s); print(json.dumps(s,indent=2))

def self_test():
    n=600; t=np.arange(n)/FS; m=pd.DataFrame({'Time':np.arange(n//2)/MS}); f=pd.DataFrame({'Time':np.arange(1,n+1)})
    fy=np.zeros(n); fy[60:240]=600.; fx=fy*.2; fz=fy*.15
    for p in [1,2]:
        for k,v in [('Fx',fx),('Fy',fy),('Fz',fz),('COPx',np.full(n,100.)),('COPz',np.full(n,100.))]: f[k+str(p)]=v
    for side in ['R','L']:
        for name in ('Heel','MT1','MT5','ASIS','PSIS'):
            for k,v in [('X',np.full(len(m),100.)),('Y',np.full(len(m),40.)),('Z',np.full(len(m),100.))]: m[side+'.'+name+k]=v
    time_check(m,f); c=contact(f,m,'R',1,70.); assert abs(c['early_peak_mu_50N']-.25)<1e-12
    assert plates('FP4, FP1')==([4,1],'OK') and plates('FP4_5, FP1')[1]=='AMBIGUOUS_ANNOTATION'
    assert runs(np.array([False,True,True,False]))==[(1,3)]
    static=m.copy(); m['R.HeelX']=100+1000*m.Time
    for side in ('R','L'):
        for name in ('ASIS','PSIS'): m[side+'.'+name+'X']=100+1000*m.Time
    m['R.MT1Y']=60.; m['R.MT5Y']=55.
    c2={**c,'plate':2,'contact_s':1.3,'toeoff_s':1.9}
    d=cycle(m,static,'R',c,c2); assert abs(d['stride_m']-1.1)<1e-9 and abs(d['MT1_central_swing_min_static_relative_mm']-20)<1e-9
    f['COPx1']=1000
    try: contact(f,m,'R',1,70.)
    except ValueError: pass
    else: raise AssertionError('bad COP not rejected')
    print('[PASS] Y-normal friction, event boundaries, annotation rejection, COP rejection, static-relative central swing and stride')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('data/external/Biomechanics/Fukuchi2018')); p.add_argument('--output',type=Path); p.add_argument('--split',choices=['development','validation','test'],default='development'); p.add_argument('--limit',type=int); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test()
    else: run(a.root,a.output or Path('results/E10/empirical_gait_'+a.split),a.split,a.limit)
