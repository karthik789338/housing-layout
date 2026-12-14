#!/usr/bin/env python3
"""Replay frozen development cycles; marker trajectory proxies, not actual impacts."""
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import e10_empirical_gait_extraction as gait

def sha(p): return gait.sha(p)
def dump(p,d): gait.dump(p,d)

def features(t,xyz,static_y,direction):
    if len(t)<11 or not np.isfinite(xyz).all(): raise ValueError('missing or short swing trajectory')
    if not np.allclose(np.diff(t),1/gait.MS,atol=1e-10): raise ValueError('nonuniform time')
    sm=savgol_filter(xyz,11,3,axis=0); v=savgol_filter(xyz,11,3,deriv=1,delta=1/gait.MS,axis=0)
    rel=(sm[:,1]-static_y)*1000; forward=v[:,[0,2]]@direction; lateral=v[:,[0,2]]@np.array([-direction[1],direction[0]])
    # Central swing only, avoiding endpoint derivative artifacts.
    central=(t>=t[0]+.2*(t[-1]-t[0]))&(t<=t[0]+.8*(t[-1]-t[0])); idx=np.flatnonzero(central)
    if len(idx)<5: raise ValueError('short central swing')
    j=idx[np.argmin(rel[idx])]
    stats={'relative_min_mm':float(rel[j]),'absolute_marker_height_at_min_mm':float(sm[j,1]*1000),'forward_velocity_at_min_mps':float(forward[j]),'vertical_velocity_at_min_mps':float(v[j,1]),'central_max_downward_speed_mps':float(max(0,-v[idx,1].min()))}
    crossings=[]
    for h in [0,3,6,12,20]:
        # Downward crossing of a static-relative marker elevation, NOT a collision test.
        a=np.flatnonzero(central[:-1]&central[1:]&(rel[:-1]>h)&(rel[1:]<=h))
        for k in a:
            w=(rel[k]-h)/(rel[k]-rel[k+1]); lerp=lambda x:float(x[k]*(1-w)+x[k+1]*w)
            crossings.append({'relative_level_mm':h,'time_s':lerp(t),'forward_velocity_mps':lerp(forward),'vertical_velocity_mps':lerp(v[:,1])})
    tr=pd.DataFrame({'time_s':t,'relative_elevation_mm':rel,'marker_height_mm':sm[:,1]*1000,'forward_velocity_mps':forward,'vertical_velocity_mps':v[:,1],'lateral_velocity_mps':lateral,'central_swing':central})
    return stats,crossings,tr

def run(root,src,out,limit):
    if out.exists() and any(out.iterdir()): raise ValueError('output directory not empty')
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((src/'manifest.json').read_text()); assert manifest['split']=='development' and manifest['limit'] is None
    assert manifest['script_sha256']==sha(Path(gait.__file__)),'extractor changed'
    for n,h in manifest['source_sha256'].items(): assert sha(root/n)==h,'source changed: '+n
    c=pd.read_csv(src/'cycles.csv'); contacts=pd.read_csv(src/'contacts.csv'); split=pd.read_csv(src/'participant_split.csv'); assert set(c.subject)<=set(split[split.split=='development'].Subject)
    assert len(c)==json.loads((src/'summary.json').read_text())['cycle_count']
    if limit: c=c.head(limit)
    rows=[];cross=[];traces=[];errors=[]
    with zipfile.ZipFile(root/'WBDSascii.zip') as z:
        static_cache={}
        for k,r in enumerate(c.itertuples(index=False)):
            key={'cycle_id':k,'subject':int(r.subject),'age_group':r.age_group,'condition':r.condition,'trial':r.trial,'side':r.side}
            try:
                sel=contacts[(contacts.trial==r.trial)&(contacts.side==r.side)]
                a=sel[sel.plate==r.start_plate];b=sel[sel.plate==r.end_plate]
                if len(a)!=1 or len(b)!=1: raise ValueError('nonunique frozen contact')
                a=a.iloc[0];b=b.iloc[0]; assert abs(b.contact_s-a.contact_s-r.stride_s)<1e-8
                m=gait.table(z,r.trial[:-4]+'mkr.txt'); sid=int(r.subject)
                if sid not in static_cache:static_cache[sid]=gait.table(z,f'WBDS{sid:02d}static1.txt')
                static=static_cache[sid]; i0=int(np.ceil(a.toeoff_s*gait.MS));i1=int(np.floor(b.contact_s*gait.MS))+1
                j0,j1=np.rint(np.array([a.contact_s,b.contact_s])*gait.MS).astype(int)
                pel=np.stack([gait.marker(m,x)[[j0,j1]] for x in ('R.ASIS','L.ASIS','R.PSIS','L.PSIS')]).mean(axis=0)
                d=pel[1,[0,2]]-pel[0,[0,2]];d/=np.linalg.norm(d)
                t=np.arange(i0,i1)/gait.MS
                for mark in ['MT1','MT5']:
                    y=gait.marker(static,r.side+'.'+mark)[:,1]; sy=float(np.nanmedian(y)); xyz=gait.marker(m,r.side+'.'+mark)[i0:i1]
                    if not np.isfinite(sy) or not np.isfinite(d).all(): raise ValueError('invalid reference')
                    s,x,tr=features(t,xyz,sy,d); kk={**key,'marker':mark}
                    rows.append({**kk,**s,'raw_frozen_central_min_mm':getattr(r,mark+'_central_swing_min_static_relative_mm'),'stride_m':r.stride_m,'stride_s':r.stride_s,'pelvis_speed_mps':r.pelvis_speed_mps,'early_peak_mu_50N':r.early_peak_mu_50N})
                    cross.extend({**kk,**e} for e in x);traces.append(tr.assign(**kk))
            except (ValueError,KeyError,IndexError,AssertionError) as e:errors.append({**key,'error':str(e)})
    pd.DataFrame(rows).to_csv(out/'marker_features.csv',index=False);pd.DataFrame(cross,columns=['cycle_id','subject','age_group','condition','trial','side','marker','relative_level_mm','time_s','forward_velocity_mps','vertical_velocity_mps']).to_csv(out/'level_crossings.csv',index=False)
    pd.DataFrame(errors,columns=['cycle_id','subject','age_group','condition','trial','side','error']).to_csv(out/'errors.csv',index=False)
    if traces:pd.concat(traces,ignore_index=True).to_csv(out/'trajectories.csv.gz',index=False)
    df=pd.DataFrame(rows)
    if len(df):
        cols=['relative_min_mm','forward_velocity_at_min_mps','vertical_velocity_at_min_mps','central_max_downward_speed_mps']; df.groupby(['subject','age_group','condition','marker'])[cols].mean().groupby(['age_group','condition','marker']).mean().to_csv(out/'participant_weighted_means.csv')
    s={'requested_cycles':len(c),'cycles_with_both_markers':int((df.groupby('cycle_id').size()==2).sum()) if len(df) else 0,'marker_records':len(rows),'crossings':len(cross),'errors':len(errors),'development_only':True,'source_sha256':{n:sha(src/n) for n in ['manifest.json','cycles.csv','contacts.csv','participant_split.csv']},'limitations':'11-frame cubic Savitzky-Golay derivative at 150 Hz; static-relative metatarsal marker levels are not sole geometry or obstacle heights; level crossings are not contact events, velocities are marker not COM velocities; no inferred injury or fall probability. Conditional on frozen accepted development cycles.'}
    dump(out/'summary.json',s);print(json.dumps(s,indent=2))
def self_test():
    t=np.arange(61)/150; xyz=np.c_[.8*t,.04+.02*(t-.2)**2,np.zeros(len(t))];s,x,tr=features(t,xyz,.03,np.array([1.,0.]));assert abs(s['forward_velocity_at_min_mps']-.8)<1e-10;assert abs(s['relative_min_mm']-10)<1e-8;assert abs(s['vertical_velocity_at_min_mps'])<1e-10;print('[PASS] trajectory derivative, axis projection, static-relative minimum')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/external/Biomechanics/Fukuchi2018'));p.add_argument('--source',type=Path,default=Path('results/E10/empirical_gait_development'));p.add_argument('--output',type=Path,default=Path('results/E10/foot_trajectory_pilot'));p.add_argument('--limit',type=int);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else run(a.root,a.source,a.output,a.limit)
