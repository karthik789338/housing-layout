#!/usr/bin/env python3
"""E10 reduced-order hazard inputs: empirical slip demand and conditional impact recovery.
No estimated contact incidence, clinical fall probability, or measured recovery threshold.
Use signed capture-point displacement from a matched unperturbed LIPM trajectory.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import pandas as pd
G=9.81; MUS=(0.,.15,.30,.45,.60,.80); DELAYS=(.10,.20,.35); REACH=(.05,.10,.20); HEIGHT_FACTORS=(.9,1.1)
def require(v,msg):
    if not v:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def shift(delta_vx,height,delay):
    """Difference in capture point relative to unperturbed motion, same fixed CoP.
    At impact delta position=0; delta velocity=delta_vx. Fixed height LIPM.
    No support change, no angular-momentum control or active muscle recovery.
    """
    w=np.sqrt(G/np.asarray(height));return np.asarray(delta_vx)/w*np.exp(w*np.asarray(delay))
def weights(d):
    n=d.groupby('subject').subject.transform('size').to_numpy();return 1/(n*d.subject.nunique())
def slip_table(d):
    rows=[]
    for (age,c),z in d.groupby(['age_group','condition']):
        w=weights(z);v=z.early_peak_mu_50N.to_numpy(float)
        require(np.isfinite(v).all() and (v>=0).all(),'invalid friction demand')
        for mu in MUS:
            gap=np.maximum(v-mu,0)
            rows.append(dict(age_group=age,condition=c,available_mu=mu,participants=z.subject.nunique(),contacts=len(z),empirical_demand_exceedance=float(w@(v>mu)),mean_positive_friction_deficit=float(w@gap),mean_required_mu=float(w@v)))
    return pd.DataFrame(rows)
def aggregate(d):
    keys=['age_group','condition','marker','relative_level_mm','surface_angle_deg','limb_mass_fraction','mu','height_factor','delay_s','correction_allowance_m']
    cols=['capture_shift_m','abs_capture_shift_m','correction_excess_m','correction_exceeds_allowance','abs_pitch_change_radps','abs_angular_impulse_Nms','abs_post_tangent_mps']
    q=d.groupby(keys+['subject'],dropna=False)[cols].mean().reset_index()
    return q.groupby(keys,dropna=False)[cols].mean().join(q.groupby(keys).subject.nunique().rename('participants')).reset_index()
def selftest():
    assert abs(shift(.2,1.,0)-.2/math.sqrt(G))<1e-12
    assert shift(-.2,1.,.2)<0 and abs(shift(-.2,1.,.35))>abs(shift(-.2,1.,.1))
    assert shift(0,1.,.35)==0
    d=pd.DataFrame(dict(subject=[1,1,2],age_group=['Older']*3,condition=['S']*3,early_peak_mu_50N=[.2,.4,.1]))
    r=slip_table(d);assert abs(r.loc[r.available_mu==.3,'empirical_demand_exceedance'].iloc[0]-.25)<1e-12
    assert (np.diff(r.empirical_demand_exceedance)<=0).all()
    print('[PASS] signed LIPM perturbation, zero disturbance, delay sensitivity, equal-participant slip demand')
def run(out):
    art=Path('results/E10/articulated_contact'); gait=Path('results/E10/empirical_gait_development'); test=Path('results/E10/empirical_test_evaluation/test');
    s=json.loads((art/'summary.json').read_text()); m=json.loads((art/'manifest.json').read_text()); t=json.loads((test/'summary.json').read_text())
    require(s['passed_cases']==s['requested_cases'] and s['errors']==0 and t['passed_predictions']==108,'previous experiment incomplete')
    for p,h in m['sources'].items():require(sha(Path(p))==h,'articulated source changed: '+p)
    split=pd.read_csv(gait/'participant_split.csv');dev=set(split.loc[split.split=='development','Subject']);c=pd.read_csv(gait/'contacts.csv');d=pd.read_csv(art/'cases.csv.gz')
    require(set(c.subject)<=dev and set(d.subject)<=dev,'nondevelopment input')
    require(len(c)==1825 and len(d)==s['passed_cases'],'input count mismatch')
    require(not d.duplicated(['crossing_id','limb_mass_fraction','surface_angle_deg','mu']).any(),'duplicate case')
    require(np.isfinite(d[['leg_length_m','com_delta_vx_mps','rest_body_delta_pitch_radps','whole_body_angular_impulse_Nms','post_tangent_mps']].to_numpy()).all(),'nonfinite dynamics')
    require((d.leg_length_m>0).all(),'invalid leg length')
    require(not out.exists() or not any(out.iterdir()),'output not empty');out.mkdir(parents=True,exist_ok=True)
    slip=slip_table(c);slip.to_csv(out/'slip_exposure.csv',index=False)
    d['abs_pitch_change_radps']=d.rest_body_delta_pitch_radps.abs();d['abs_angular_impulse_Nms']=d.whole_body_angular_impulse_Nms.abs();d['abs_post_tangent_mps']=d.post_tangent_mps.abs()
    # Preserve individual conditional events for Monte Carlo replay; do not infer contact probabilities.
    d.to_csv(out/'conditional_impact_bank.csv.gz',index=False)
    ag=[]; trends=[]
    for h in HEIGHT_FACTORS:
        for delay in DELAYS:
            z=d.copy();z['height_factor']=h;z['delay_s']=delay;z['capture_shift_m']=shift(z.com_delta_vx_mps,h*z.leg_length_m,delay);z['abs_capture_shift_m']=z.capture_shift_m.abs()
            for allowance in REACH:
                z['correction_allowance_m']=allowance;z['correction_excess_m']=np.maximum(z.abs_capture_shift_m-allowance,0);z['correction_exceeds_allowance']=(z.correction_excess_m>1e-9).astype(float)
                ag.append(aggregate(z))
                # Paired comparison on the same hypothetical impact; scenario only.
                piv=z.pivot(index=['crossing_id','limb_mass_fraction','surface_angle_deg'],columns='mu',values='correction_excess_m')
                for lo,hi in zip(MUS,MUS[1:]):
                    for angle,v in (piv[hi]-piv[lo]).groupby(level='surface_angle_deg'):
                        trends.append(dict(height_factor=h,delay_s=delay,correction_allowance_m=allowance,surface_angle_deg=angle,mu_low=lo,mu_high=hi,pairs=len(v),increased=int((v>1e-9).sum()),decreased=int((v<-1e-9).sum()),tied=int((v.abs()<=1e-9).sum()),mean_change_m=float(v.mean())))
    a=pd.concat(ag,ignore_index=True);a.to_csv(out/'conditional_recovery_summary.csv',index=False);pd.DataFrame(trends).to_csv(out/'recovery_friction_trends.csv',index=False)
    manifest=dict(sources={str(p):sha(p) for p in [art/'manifest.json',art/'cases.csv.gz',gait/'contacts.csv',gait/'participant_split.csv',test/'summary.json',Path(__file__)]},height_factors=HEIGHT_FACTORS,delay_s=DELAYS,correction_allowance_m=REACH,gravity=G,friction=MUS,method='Matched fixed-CoP linear inverted pendulum perturbation; correction allowance scenario, not fitted capacity; angular disturbance separately retained; all-contact empirical demand exceedance, no contact incidence.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    summary=dict(development_contacts=len(c),contact_participants=c.subject.nunique(),conditional_impacts=len(d),impact_participants=d.subject.nunique(),slip_rows=len(slip),recovery_parameter_settings=len(HEIGHT_FACTORS)*len(DELAYS)*len(REACH),conditional_recovery_evaluations=len(d)*len(HEIGHT_FACTORS)*len(DELAYS)*len(REACH),recovery_summary_rows=len(a),paired_trend_rows=len(trends),limitations='Empirical demand exceedance is not measured slip probability. Contact bank conditioned on hypothetical impacts, marker crossings not collisions. LIPM fixed height and CoP, no active recovery or angular coupling; allowances and delays hypothetical, not fall thresholds. No annual injury probability or costs.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--output',type=Path,default=Path('results/E10/hazard_model'));a=p.parse_args();selftest() if a.self_test else run(a.output)
