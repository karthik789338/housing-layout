"""E04c: first recovery-exceedance contact-location attenuation scenarios.
Not actual falls, impacts, peak forces, injuries, or clinical risk estimates.
Run from SafeRetrofit project root. No new dependencies beyond numpy/pandas.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('results/E04/recovery_pilot')
ROUTES=Path('results/E02/route_pilot')
MATERIAL=Path('results/E01/material_pilot/material_registry.json')
OUT=Path('results/E04/impact_pilot')
EPS=1e-7
SCENARIOS=('nominal_no_unknown_credit','zero_attenuation','low_attenuation','high_attenuation','nominal_unknown_envelope')
LIMITS=('Recovery exceedance is not a fall. The planned step endpoint is a contact-location surrogate, not a predicted impact location; '
 'no actual body trajectory, impact direction, energy, force in newtons, injury probability or economic loss. '
 'Each journey uses at most one hypothetical unit-reference-force event. Bounds cover possible first exceedance steps under E04b friction uncertainty; '
 'they are model bounds, not confidence intervals. Unknown surface attenuation receives no credit in nominal and [0,1] remaining force in the envelope '
 'under a no-amplification assumption. Hard-floor attenuation is scenario-only; underlayment effects on gait and balance are excluded. '
 'No transfers, return journeys or field validation.')

def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def close(a,b,msg):need(np.allclose(a,b,atol=EPS,rtol=1e-9),msg)
def first(r,k,mask,n):
    out=np.full(n,np.iinfo(np.int64).max,dtype=np.int64)
    np.minimum.at(out,r[mask],k[mask]);return np.where(out==np.iinfo(np.int64).max,-1,out)

def load_pair(sp,ep,c,row):
    f=pd.read_csv(sp).sort_values(['replicate','step_index']).reset_index(drop=True)
    e=pd.read_csv(ep).sort_values('replicate').reset_index(drop=True)
    n=int(row.journeys);need(n>0 and len(e)==n and len(f)==int(row.steps),'Input counts mismatch')
    r=f.replicate.to_numpy(int);k=f.step_index.to_numpy(int)
    need(np.array_equal(f.replicate,r) and np.array_equal(f.step_index,k),'Noninteger step identifiers')
    need(np.array_equal(e.replicate,np.arange(n)) and np.all((r>=0)&(r<n)&(k>=0)),'Invalid episode identifiers')
    need(np.array_equal(f.groupby('replicate').cumcount(),k) and (np.bincount(r,minlength=n)>0).all(),'Missing or duplicate steps')
    lo=f.excess_lower.to_numpy(float);hi=f.excess_upper.to_numpy(float)
    need(np.isfinite(lo).all() and np.isfinite(hi).all() and (lo>=0).all() and (hi>=lo).all(),'Invalid excess bounds')
    cap=f.capacity.to_numpy(float);dl=f.demand_lower.to_numpy(float);du=f.demand_upper.to_numpy(float)
    need(np.isfinite(np.column_stack([cap,dl,du])).all() and (cap>0).all() and (dl>=0).all() and (du>=dl).all(),'Invalid demand/capacity')
    close(lo,np.maximum(0.,dl-cap),'Lower excess mismatch');close(hi,np.maximum(0.,du-cap),'Upper excess mismatch')
    L=float(c['route_length_m']);s=f.end_m.to_numpy(float);t=f.end_time_s.to_numpy(float)
    need(np.isfinite(s).all() and np.isfinite(t).all() and (s>0).all() and (s<=L+EPS).all() and (t>0).all(),'Invalid step position/time')
    need((s[k>0]>np.roll(s,1)[k>0]).all() and (t[k>0]>np.roll(t,1)[k>0]).all(),'Nonmonotonic journey')
    close(f.groupby('replicate').end_m.last(),L,'Endpoint mismatch')
    # Verify inherited endpoint surface labels; permit round-trip CSV rounding at boundaries only.
    ends=[];names=[];last=0.
    for seg in c['surface_segments']:
        a,b=float(seg['start_m']),float(seg['end_m']);need(np.isfinite([a,b]).all() and abs(a-last)<=EPS and b>a,'Invalid surface partition')
        close(b-a,float(seg['length_m']),'Interval length mismatch');names.append(seg['surface']);ends.append(b);last=b
    need(bool(ends) and abs(last-L)<=EPS,'Incomplete surface partition')
    names=np.asarray(names,dtype=str);ends=np.asarray(ends);idx=np.minimum(np.searchsorted(ends,s,side='right'),len(ends)-1)
    surfaces=f.surface.to_numpy(str);good=surfaces==names[idx]
    for i in np.flatnonzero(~good):
        j=idx[i];adj=[a for a in [j-1,j+1] if 0<=a<len(names) and abs(s[i]-ends[min(a,j)])<=EPS]
        need(any(surfaces[i]==names[a] for a in adj),'Step surface mismatch')
    for b,x in [('lower',lo),('upper',hi)]:
        mask=x>0;cnt=np.bincount(r,weights=mask,minlength=n)
        need(np.array_equal(cnt,e['exceedance_steps_'+b]),'E04b count mismatch')
        need(np.array_equal(first(r,k,mask,n),e['first_exceedance_step_'+b]),'E04b first-event mismatch')
        close(np.bincount(r,weights=x,minlength=n),e['sum_excess_'+b],'E04b severity mismatch')
        close((cnt>0).mean(),getattr(row,'any_exceedance_'+b),'E04b occurrence summary mismatch')
        close(cnt.mean(),getattr(row,'mean_exceedance_steps_'+b),'E04b step summary mismatch')
    return f,e

def possible_first(f,e):
    r=f.replicate.to_numpy(int);k=f.step_index.to_numpy(int);n=len(e)
    lo=e.first_exceedance_step_lower.to_numpy(int);hi=e.first_exceedance_step_upper.to_numpy(int)
    need(np.all((lo<0)|((hi>=0)&(hi<=lo))),'Invalid first-event ordering')
    # A possible first event must exceed the upper threshold and occur no later
    # than the first guaranteed exceedance. This is an outer set, not a distribution.
    possible=(f.excess_upper.to_numpy(float)>0)&((lo[r]<0)|(k<=lo[r]))
    cnt=np.bincount(r,weights=possible,minlength=n).astype(int)
    need(np.array_equal(cnt>0,hi>=0),'Possible first-event set mismatch')
    hard=f.surface.to_numpy(str)=='hard_floor'
    hard_count=np.bincount(r,weights=possible&hard,minlength=n).astype(int)
    unknown_count=cnt-hard_count
    return r,possible,hard,lo,hi,cnt,hard_count,unknown_count

def evaluate(f,e,alpha):
    r,possible,hard,lo,hi,cnt,hc,uc=possible_first(f,e);n=len(e)
    result=pd.DataFrame(dict(replicate=e.replicate,first_definite_step=lo,first_possible_step=hi,
        possible_first_count=cnt,possible_hard_floor_count=hc,possible_unknown_surface_count=uc))
    # Actual impact location is not identified. Surface at planned endpoint is only a surrogate.
    for b,ix in [('definite',lo),('possible',hi)]:
        keep=ix[r]==f.step_index.to_numpy(int);arr=np.full(n,'NO_EVENT',dtype=object)
        arr[r[keep]]=f.surface.to_numpy(str)[keep];result['first_'+b+'_surface']=arr
    occurrence_lo=lo>=0;occurrence_hi=hi>=0
    output={}
    for name,a,unknown_min,unknown_max in [
        (SCENARIOS[0],alpha,1.,1.),(SCENARIOS[1],0.,1.,1.),
        (SCENARIOS[2],.20 if alpha>0 else 0.,1.,1.),
        (SCENARIOS[3],.45 if alpha>0 else 0.,1.,1.),
        (SCENARIOS[4],alpha,0.,1.)]:
        low_ratio=np.where(hard,1-a,unknown_min);high_ratio=np.where(hard,1-a,unknown_max)
        low=np.full(n,np.inf);high=np.zeros(n)
        np.minimum.at(low,r[possible],low_ratio[possible]);np.maximum.at(high,r[possible],high_ratio[possible])
        low=np.where(occurrence_lo,low,0.);high=np.where(occurrence_hi,high,0.)
        need(np.isfinite(low).all() and np.all((low>=0)&(high>=low)&(high<=1)),'Invalid impact proxy envelope')
        result[name+'_lower']=low;result[name+'_upper']=high
        output[name]=dict(hard_floor_attenuation=a,unknown_remaining_force_min=unknown_min,unknown_remaining_force_max=unknown_max,
            journeys=n,any_exceedance_lower=float(occurrence_lo.mean()),any_exceedance_upper=float(occurrence_hi.mean()),
            mean_unit_impact_proxy_lower=float(low.mean()),mean_unit_impact_proxy_upper=float(high.mean()),
            definite_first_hard_floor=int(((lo>=0)&(result.first_definite_surface=='hard_floor')).sum()),
            possible_first_hard_floor=int(((hi>=0)&(result.first_possible_surface=='hard_floor')).sum()),
            journeys_with_possible_first_unknown_surface=int((uc>0).sum()),
            journeys_with_multiple_possible_first_steps=int((cnt>1).sum()))
    # No attenuation must reproduce occurrence exactly. Stronger attenuation cannot increase either bound.
    close(result[SCENARIOS[1]+'_lower'],occurrence_lo,'Zero attenuation lower mismatch')
    close(result[SCENARIOS[1]+'_upper'],occurrence_hi,'Zero attenuation upper mismatch')
    for b in ['lower','upper']:
        a=[result[x+'_'+b].to_numpy() for x in [SCENARIOS[3],SCENARIOS[0],SCENARIOS[2],SCENARIOS[1]]]
        need(all(np.all(x<=y+EPS) for x,y in zip(a,a[1:])),'Attenuation monotonicity failed')
        if alpha==0:close(a[0],a[-1],'Standard floor scenario mismatch')
    need(np.all(result[SCENARIOS[4]+'_lower']<=result[SCENARIOS[0]+'_lower']+EPS) and np.all(result[SCENARIOS[4]+'_upper']>=result[SCENARIOS[0]+'_upper']-EPS),'Unknown envelope mismatch')
    return result,output

def self_test():
    f=pd.DataFrame(dict(replicate=[0,0,0,1,1,2,2,3,3],step_index=[0,1,2,0,1,0,1,0,1],
        excess_lower=[0,1,1,0,0,0,0,1,0],excess_upper=[1,1,1,0,1,0,0,1,1],
        surface=['rug','hard_floor','rug','hard_floor','hard_floor','rug','hard_floor','hard_floor','rug']))
    e=pd.DataFrame(dict(replicate=range(4),first_exceedance_step_lower=[1,-1,-1,0],first_exceedance_step_upper=[0,1,-1,0]))
    result,out=evaluate(f,e,.35);close(result[SCENARIOS[0]+'_lower'],[.65,0,0,.65],'First-event lower')
    close(result[SCENARIOS[0]+'_upper'],[1,.65,0,.65],'First-event upper')
    close(result[SCENARIOS[4]+'_lower'],[0,0,0,.65],'Unknown surface envelope')
    need(np.array_equal(result.possible_first_count,[2,1,0,1]),'Exclude later steps')
    z,_=evaluate(f,e,0.);close(z[SCENARIOS[0]+'_upper'],[1,1,0,1],'Standard floor')
    print('[PASS] first-event uncertainty, no-event control, unknown-surface envelope, zero attenuation, monotonicity, standard floor')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--input',type=Path,default=ROOT);p.add_argument('--route-input',type=Path,default=ROUTES);p.add_argument('--material-registry',type=Path,default=MATERIAL);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--layout',choices=list('ABCD'));a=p.parse_args()
    if a.self_test:self_test();return
    root,rr,out=a.input,a.route_input,a.output
    need(out.resolve() not in (root.resolve(),rr.resolve()),'Output equals input')
    sm=read(root/'summary.json');need(set(sm['status'])=={'PASS'} and sm['failed_controls']==0,'E04b not verified')
    df=pd.read_csv(root/'recovery_summary.csv');need(len(df)==sm['requested_pairs'] and not df.duplicated(['candidate_id','profile']).any() and (df.status=='PASS').all() and df.journeys.sum()==sm['journeys'] and df.steps.sum()==sm['steps'],'Invalid recovery summary')
    reg=read(a.material_registry);need(reg['attenuation']=={'standard':0.,'impact_absorbing':.35} and reg['attenuation_sensitivity']=={'standard':[0.],'impact_absorbing':[0.,.20,.35,.45]},'Material registry changed; review scenario assumptions')
    if a.layout:df=df[df.layout.str.startswith('layout_'+a.layout+'_')]
    need(len(df)>0,'No selected pairs');out.mkdir(parents=True,exist_ok=True);(out/'episodes').mkdir(exist_ok=True)
    hashes={str(x):digest(x) for x in [root/'summary.json',root/'recovery_summary.csv',a.material_registry]}
    dump(out/'impact_parameters.json',dict(scenarios=list(SCENARIOS),material_attenuation=reg['attenuation'],material_sensitivity=reg['attenuation_sensitivity'],reference_force_ratio=1.,limitations=LIMITS))
    rows=[];sens=[];errors=[]
    for row in df.itertuples(index=False):
        ident=f'{row.candidate_id}_{row.profile}';meta=dict(candidate_id=row.candidate_id,profile=row.profile,layout=row.layout,label=row.label)
        try:
            rp=rr/'routes'/ident/'route.json';sp=root/'steps'/f'{ident}.csv.gz';ep=root/'episodes'/f'{ident}.csv'
            need(sm['input_sha256'].get(str(rp))==digest(rp),'E04b route provenance mismatch');hashes.update({str(x):digest(x) for x in [rp,sp,ep]})
            c=read(rp);need(c['schema_version']==1 and c['units']=='m' and all(c[k]==v for k,v in meta.items()),'Route identity mismatch')
            mat=c['material'];x12=mat['X12'];need(x12==c['variables']['X12'] and x12 in reg['attenuation'],'Underlayment identity mismatch')
            alpha=reg['attenuation'][x12];close(mat['hard_floor_force_attenuation'],alpha,'Underlayment attenuation mismatch');close(mat['hard_floor_peak_force_ratio'],1-alpha,'Force ratio mismatch')
            f,e=load_pair(sp,ep,c,row);result,ss=evaluate(f,e,alpha);result.to_csv(out/'episodes'/f'{ident}.csv',index=False)
            rows.append(dict(**meta,X12=x12,status='PASS',steps=len(f),**ss[SCENARIOS[0]]))
            sens.extend(dict(**meta,X12=x12,scenario=name,**v) for name,v in ss.items());print(ident,'PASS',flush=True)
        except Exception as ex:
            errors.append(dict(**meta,error=repr(ex)));rows.append(dict(**meta,status='ERROR'));print(ident,'ERROR',repr(ex),flush=True)
    tab=pd.DataFrame(rows);tab.to_csv(out/'impact_summary.csv',index=False);pd.DataFrame(sens).to_csv(out/'sensitivity.csv',index=False);pd.DataFrame(errors,columns=['candidate_id','profile','layout','label','error']).to_csv(out/'errors.csv',index=False)
    summary=dict(requested_pairs=len(df),status=dict(Counter(tab.status)),journeys=int(tab.get('journeys',pd.Series(dtype=float)).sum()),steps=int(tab.get('steps',pd.Series(dtype=float)).sum()),sensitivity_rows=len(sens),seed=sm['seed'],input_sha256=hashes,limitations=LIMITS)
    dump(out/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='input_sha256'},indent=2))
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
