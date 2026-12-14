"""E06a: quantity-based incremental renovation cost scenarios for E05 candidate pool.
Run from SafeRetrofit root. No changes to E05 outputs. Not a contractor estimate.
"""
import argparse, hashlib, json, math, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import shape

CONTROL=Path('results/E05/controlled_pilot')
INTERACTION=Path('results/E05/interaction_pilot')
STRUCT=Path('results/E01/structural_pilot')
OUT=Path('results/E06/cost_pilot')
LEVELS=('low','central','high')
EPS=1e-7
LIMITS=('Illustrative USD cost scenarios with mixed-year published anchors, not inflation-adjusted local bids or probability intervals. '
        'Assumed non-load-bearing corridor/door work; corridor segments are work-package proxies, not structural takeoffs. '
        'Floor replacement priced over entire modeled clear floor area including furniture footprints; shared base replacement counted once for X9+X12. '
        'Light positions matched at 10 mm; unmatched sources require installation/removal; X5 replaces matched fixtures, other flux adjustments assumed free on adjustable fixtures. '
        'Idealized sources are not electrical products. No site assessment, taxes, permits, engineering, utility relocation, major demolition, '
        'clinical fall/injury costs, full compliance, or construction feasibility. Reference has zero incremental renovation cost, not zero lifetime cost.')
# Explicit provenance: rates are chosen scenarios, not direct observations.
# Each low/central/high triplet is a USD unit rate; independent inputs can be edited.
RATES={
 'corridor_segment':dict(unit='segment',rates=[1500,3000,6000],basis='ASSUMED_PACKAGE',source='https://homeguide.com/costs/cost-to-remove-a-wall',note='Non-load-bearing removal and reconstruction scenario; not a quoted hallway price.'),
 'door_widening':dict(unit='door',rates=[500,1200,2500],basis='GUIDE_INFORMED_SCENARIO',source='https://homeguide.com/costs/interior-door-installation-cost',note='Assumed non-load-bearing interior opening work.'),
 'threshold_removal':dict(unit='threshold',rates=[50,125,300],basis='ASSUMED_PACKAGE',source='https://www.angi.com/articles/doorway-floor-transition-guide.htm',note='Supply guide only; removal and flush repair costs assumed.'),
 'grab_bar':dict(unit='bar',rates=[75,150,400],basis='STUDY_INFORMED_SCENARIO',source='https://pmc.ncbi.nlm.nih.gov/articles/PMC8020400/',note='2021 study quotes for three bars, not per-bar prices; selected per-bar scenarios.'),
 'light_replace':dict(unit='source',rates=[75,150,300],basis='GUIDE_INFORMED_SCENARIO',source='https://homeguide.com/costs/cost-to-replace-or-repair-a-light-fixture',note='Existing wiring assumed; source proxy treated as fixture.'),
 'light_new':dict(unit='source',rates=[150,300,650],basis='GUIDE_INFORMED_SCENARIO',source='https://homeguide.com/costs/electrician-cost-per-hour',note='New or relocated point with accessible wiring; no major rewiring.'),
 'light_remove':dict(unit='source',rates=[25,75,150],basis='ASSUMED_PACKAGE',source='',note='Removal and minor patch allowance; no salvage credit.'),
 'motion_control':dict(unit='system',rates=[100,200,350],basis='GUIDE_INFORMED_SCENARIO',source='https://homeguide.com/costs/cost-to-install-or-replace-a-light-switch',note='One shared controller assumed.'),
 'contrast_treatment':dict(unit='feature',rates=[15,40,100],basis='ASSUMED_PACKAGE',source='',note='Treatment of each remaining raised feature, not a verified optical product.'),
 'floor_replacement':dict(unit='m2',rates=[100,125,150],basis='GUIDE_INFORMED_SCENARIO',source='https://homewyse.com/services/cost_to_install_vinyl_tile_flooring.html',note='May 2026 $9.16–13.63/ft2 approximately $98.6–146.7/m2; rounded installation scenario, not specific slip-resistant product.'),
 'traction_finish_premium':dict(unit='m2',rates=[10,30,60],basis='ASSUMED_PREMIUM',source='',note='Incremental finish premium; no verified product at mu=0.60.'),
 'impact_floor_premium':dict(unit='m2',rates=[50,196,511],basis='STUDY_INFORMED_SCENARIO',source='https://pmc.ncbi.nlm.nih.gov/articles/PMC5293217/',note='2017 review incremental compliant flooring cost in 2015 USD: range 50.27–511.29/m2, mean 196.30; rounded, no inflation adjustment or residential transfer validation.'),
 'transition_removal':dict(unit='strip',rates=[50,125,300],basis='ASSUMED_PACKAGE',source='https://www.angi.com/articles/doorway-floor-transition-guide.htm',note='Strip material anchor only; flush repair assumed.'),
 'rug_removal':dict(unit='rug',rates=[0,25,75],basis='ASSUMED_PACKAGE',source='',note='DIY zero-cost to paid removal/disposal scenario.'),
}

def need(v,msg):
    if not v:raise ValueError(msg)
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check_rates(rates):
    need(set(rates)==set(RATES),'Rate keys mismatch')
    for k,r in rates.items():
        v=r['rates'];need(r['unit']==RATES[k]['unit'] and len(v)==3 and all(math.isfinite(x) and x>=0 for x in v) and v==sorted(v),f'Invalid rates {k}')

def by_name(seq):
    d={x['name']:x for x in seq};need(len(d)==len(seq),'Duplicate named element');return d

def source_match(a,b,tol=.01):
    # Deterministic maximum-cardinality matching for close positions, not count-only matching.
    aa=np.array([[x[k] for k in ('x_m','y_m','z_m')] for x in a],float).reshape(-1,3)
    bb=np.array([[x[k] for k in ('x_m','y_m','z_m')] for x in b],float).reshape(-1,3)
    edges=[list(np.flatnonzero(np.linalg.norm(bb-x,axis=1)<=tol)) for x in aa];assigned={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in assigned or augment(assigned[j],seen):assigned[j]=i;return True
        return False
    return sum(augment(i,set()) for i in range(len(aa)))

def quantities(entry,c,bc,config,bconfig,area):
    v=entry['variables'];bv=bc['variables'];changes={k for k in v if v[k]!=bv[k]}
    expected=set() if entry['intervention']=='B0' else set(entry['intervention'].split('+'))
    need(changes==expected,'Intervention mapping mismatch '+entry['candidate_id'])
    q={}
    def add(k,n):
        need(math.isfinite(n) and n>=0,'Invalid quantity '+k)
        if n>EPS:q[k]=float(n)
    bd=by_name(bc['doorways']);dd=by_name(c['doorways']);need(bd.keys()==dd.keys(),'Door topology changed')
    widened=sum(dd[k]['width']>bd[k]['width']+EPS for k in bd)
    removed=sum(dd[k]['threshold_m']<bd[k]['threshold_m']-EPS for k in bd)
    need(bool(widened)==('X2' in changes) and bool(removed)==('X3' in changes),'Door change mismatch')
    add('door_widening',widened);add('threshold_removal',removed)
    if 'X1' in changes:
        # Count modified named hall/corridor spaces, not every adjoining room.
        old=by_name(bconfig['spaces']);new=by_name(config['spaces']);need(old.keys()==new.keys(),'Space topology changed')
        n=sum((old[k]['type'] in ('hall','hallway','corridor') or k.startswith('hall')) and any(abs(old[k][f]-new[k][f])>EPS for f in ('x','y','w','h')) for k in old)
        need(n>0,'No modified corridor');add('corridor_segment',n)
    bars=lambda z:{x['name'] for x in z['objects'] if x['kind']=='grab_bar_proxy'}
    nb=len(bars(c)-bars(bc));need(bool(nb)==('X4' in changes),'Grab bar mapping mismatch');add('grab_bar',nb)
    feats=by_name(c['floor_features']);basefeats=by_name(bc['floor_features'])
    for var,key,rate in [('X10','transition_strip','transition_removal'),('X11','rug_proxy','rug_removal')]:
        n=int(key in basefeats and key not in feats);need(bool(n)==(var in changes),'Feature mapping mismatch '+var);add(rate,n)
    if 'X8' in changes:add('contrast_treatment',sum(d['threshold_m']>EPS for d in dd.values())+len(feats))
    if 'X7' in changes:add('motion_control',1)
    old=bc['lighting']['sources'];new=c['lighting']['sources'];m=source_match(old,new)
    add('light_new',len(new)-m);add('light_remove',len(old)-m)
    if 'X5' in changes:add('light_replace',m)
    if changes&{'X9','X12'}:add('floor_replacement',area)
    if 'X9' in changes:add('traction_finish_premium',area)
    if 'X12' in changes:add('impact_floor_premium',area)
    if not changes:need(not q,'Reference must have zero costs')
    return q

def cost(q,rates):
    return [sum(q[k]*rates[k]['rates'][i] for k in q) for i in range(3)]

def main(args):
    rates=read(args.rates) if args.rates else RATES;check_rates(rates)
    hashes={};entries=[];cases={};base={};cache={}
    def tracked(p):hashes[str(p)]=sha(p);return read(p)
    for root in (args.control,args.interaction):
        man=tracked(root/'design_manifest.json');gs=tracked(root/'generation_summary.json');need(gs['requested']==gs['passed'] and not gs['errors'],'Generation incomplete')
        need(len(man['jobs'])==gs['passed'],'Manifest count mismatch')
        for j in man['jobs']:
            if args.layout and not j['layout'].startswith('layout_'+args.layout+'_'):continue
            cid=j['candidate_id'];need(cid not in cases,'Duplicate candidate ID');c=tracked(root/'integrated'/'candidates'/cid/'candidate.json')
            need(c['candidate_id']==cid and c['layout']==j['layout'] and c['units']=='m','Candidate identity mismatch '+cid)
            structural_keys=('X1','X2','X3')
            need(all(c['variables'][k]==j['variables'][k] for k in j['variables'] if k not in structural_keys),'Nonstructural variable mismatch '+cid)
            need({k:j['variables'][k] for k in structural_keys} in c['structural_request_aliases'],'Structural alias mismatch '+cid)
            # Requested levels are distinct from canonical aliases of identical geometry.
            c['variables']=j['variables'].copy()
            need(c['lighting']['target_status']=='ATTAINED','Lighting target not attained')
            sid=c['structural_id']
            if sid not in cache:
                cp=args.structural/'configs'/f'{sid}.yaml';rp=args.structural/'routes'/f'{sid}.json'
                hashes[str(cp)]=sha(cp);raw=tracked(rp);cfg=yaml.safe_load(cp.read_text());free=shape(raw['free']);need(free.is_valid and free.area>0,'Invalid floor area')
                cache[sid]=(cfg,free.area)
            cases[cid]=c;entries.append(j)
            if j['intervention']=='B0':need(j['layout'] not in base,'Duplicate reference');base[j['layout']]=c
    rows=[];items=[]
    for e in entries:
        c=cases[e['candidate_id']];bc=base[e['layout']];cfg,area=cache[c['structural_id']];bcfg,_=cache[bc['structural_id']]
        q=quantities(e,c,bc,cfg,bcfg,area);v=cost(q,rates)
        row=dict(candidate_id=e['candidate_id'],layout=e['layout'],intervention=e['intervention'],floor_scope_m2=area,source_count=len(c['lighting']['sources']),below_reference_count=c['accessibility']['below_reference_count'],full_compliance=c['accessibility']['full_compliance'],construction_feasibility='UNKNOWN')
        row.update({f'cost_{k}_usd':x for k,x in zip(LEVELS,v)});rows.append(row)
        for k,n in q.items():
            r=rates[k];items.append(dict(candidate_id=e['candidate_id'],layout=e['layout'],intervention=e['intervention'],item=k,quantity=n,unit=r['unit'],basis=r['basis'],**{f'unit_{l}_usd':x for l,x in zip(LEVELS,r['rates'])},**{f'cost_{l}_usd':n*x for l,x in zip(LEVELS,r['rates'])}))
    costs=pd.DataFrame(rows);need(not costs.duplicated(['layout','intervention']).any(),'Duplicate decisions')
    p=args.interaction/'analysis'/'expanded_scenario_scores.csv';hashes[str(p)]=sha(p);s=pd.read_csv(p)
    if args.layout:s=s[s.layout.str.startswith('layout_'+args.layout+'_')].copy()
    need(set(s.candidate_id)==set(costs.candidate_id) and not s.duplicated(['candidate_id','profile','scenario']).any(),'Score/cost coverage mismatch')
    need(s.groupby('candidate_id').size().eq(189).all() and s.groupby(['candidate_id','profile']).size().eq(27).all() and set(s.profile)=={f'P{i}' for i in range(1,8)} and s.scenario.nunique()==27,'Incomplete score grid')
    need(np.isfinite(s[['impact','occurrence','severity']].to_numpy()).all(),'Nonfinite score')
    joined=s.merge(costs,on=['candidate_id','layout','intervention'],validate='many_to_one');need(len(joined)==len(s),'Join lost rows')
    # Pool scores retain all candidates including partial-screen failures; no compliance claim.
    args.output.mkdir(parents=True,exist_ok=False)
    write(args.output/'cost_rates.json',rates);write(args.output/'input_sha256.json',hashes)
    costs.to_csv(args.output/'candidate_costs.csv',index=False);pd.DataFrame(items).to_csv(args.output/'quantity_takeoff.csv',index=False);joined.to_csv(args.output/'costed_scenario_scores.csv',index=False)
    summary=dict(candidates=len(costs),references=int((costs.intervention=='B0').sum()),cost_items=len(items),score_rows=len(joined),cost_levels=list(LEVELS),by_layout=costs.groupby('layout').size().to_dict(),central_cost_min=float(costs.cost_central_usd.min()),central_cost_max=float(costs.cost_central_usd.max()),reference_cost_zero=bool((costs.loc[costs.intervention=='B0',[f'cost_{k}_usd' for k in LEVELS]]==0).all().all()),full_compliance=costs.full_compliance.value_counts().to_dict(),limitations=LIMITS)
    write(args.output/'summary.json',summary);print(json.dumps(summary,indent=2))

def self_test():
    check_rates(RATES)
    s=lambda x:dict(x_m=x,y_m=0,z_m=2.5)
    assert source_match([s(0),s(1)],[s(0.001),s(2)])==1
    assert source_match([s(0),s(.009)],[s(.005),s(-.009)])==2
    b=dict(variables={f'X{i}':0 for i in range(1,13)},doorways=[dict(name='d',width=.91,threshold_m=.012)],objects=[],floor_features=[dict(name='rug_proxy'),dict(name='transition_strip')],lighting={'sources':[s(0),s(1)]})
    import copy
    def test(changes):
        c=copy.deepcopy(b)
        for k in changes:c['variables'][k]=1
        e=dict(variables=c['variables'],intervention='+'.join(changes) if changes else 'B0',candidate_id='test')
        return c,e
    cfg={'spaces':[]}
    c,e=test([]);assert quantities(e,c,b,cfg,cfg,20)=={}
    c,e=test(['X9','X12']);q=quantities(e,c,b,cfg,cfg,20);assert q=={'floor_replacement':20,'traction_finish_premium':20,'impact_floor_premium':20};assert cost(q,RATES)==[3200,7020,14420]
    c,e=test(['X5','X7']);q=quantities(e,c,b,cfg,cfg,20);assert q=={'motion_control':1,'light_replace':2}
    c,e=test(['X2','X3']);c['doorways'][0].update(width=1.,threshold_m=0);assert quantities(e,c,b,cfg,cfg,20)=={'door_widening':1,'threshold_removal':1}
    c,e=test(['X11']);c['floor_features']=c['floor_features'][1:];assert quantities(e,c,b,cfg,cfg,20)=={'rug_removal':1}
    print('[PASS] rates, matching, zero reference, shared flooring, lighting, door and rug takeoff')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--control',type=Path,default=CONTROL);p.add_argument('--interaction',type=Path,default=INTERACTION);p.add_argument('--structural',type=Path,default=STRUCT);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--rates',type=Path);p.add_argument('--layout',choices=list('ABCD'));a=p.parse_args();self_test() if a.self_test else main(a)
