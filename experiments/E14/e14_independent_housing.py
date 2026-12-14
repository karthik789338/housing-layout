#!/usr/bin/env python3
"""E14 held-out ProcTHOR housing transfer. Reuse frozen development implementations.
Run from SafeRetrofit root. Separate workspace; no modification of development results.
No clinical validation. Selection on each new house, then fresh-draw replay of frozen choices.
"""
import argparse, csv, gzip, hashlib, json, math, os, random, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

ROOT=Path.cwd().resolve()
WORK=ROOT/'results/E14/independent_housing'
SCRIPTS={'inventory':'E09/e09_procthor_inventory.py','asset':'E09/e09_procthor_asset_audit.py','nav':'E09/e09_procthor_furnished_navigation.py','retrofit':'E11/e11_furnished_retrofit.py','mc':'E12/e12_furnished_monte_carlo.py','cost':'E13/e13_furnished_pareto.py','target':'E14/e14_fixed_occupant_cost.py'}
DATA=ROOT/'data/external/ProcTHOR'
SEED=2038; SELECT_SEED=2039; REPLAY_SEED=2040; PER_TIER=20
TIERS=('1-3','4-6','7+')

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.part');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def write(p,rows,fields):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def fingerprint(h):
    # Typed room polygons, invariant to translation, quarter turns and reflections.
    # Centimetre rounding; does not establish near-duplicate independence.
    rooms=[(r['roomType'],[(float(p['x']),float(p['z'])) for p in r['floorPolygon']]) for r in h['rooms']]
    variants=[]
    for swap in (False,True):
        for sx in (-1,1):
            for sz in (-1,1):
                rr=[(t,[(sx*(z if swap else x),sz*(x if swap else z)) for x,z in pp]) for t,pp in rooms]
                ax=min(x for _,pp in rr for x,z in pp);az=min(z for _,pp in rr for x,z in pp)
                canonical=sorted((t,sorted((round((x-ax)*100),round((z-az)*100)) for x,z in pp)) for t,pp in rr)
                variants.append(json.dumps(canonical,separators=(',',':')))
    return hashlib.sha256(min(variants).encode()).hexdigest()
def symlink(p,t):
    if p.is_symlink():need(p.resolve()==t.resolve(),'wrong link '+str(p))
    else:need(not p.exists(),'unexpected existing path '+str(p));p.symlink_to(t,target_is_directory=True)
def execute(key,args=(),bio=False):
    python=ROOT/('.venv-biomechanics/bin/python' if bio else '.venv/bin/python')
    cmd=[str(python),'-u',str(ROOT/'experiments'/SCRIPTS[key]),*map(str,args)]
    print('RUN',*cmd,flush=True);subprocess.run(cmd,cwd=WORK,check=True)
def inventory_files(out,items,records,summary):
    import e09_procthor_inventory as inv
    out.mkdir(parents=True,exist_ok=False);assets=Counter()
    with (out/'pilot_houses.jsonl').open('w') as f:
        for r,h in items:
            f.write(json.dumps({'house_index':r['house_index'],'house':h},separators=(',',':'))+'\n');assets.update(str(o.get('assetId','UNKNOWN')) for o in inv.objects(h.get('objects',[])))
    write(out/'inventory.csv',records,inv.FIELDS);write(out/'pilot_selection.csv',[r for r,h in items],inv.FIELDS)
    write(out/'pilot_asset_ids.csv',[dict(asset_id=k,count=v) for k,v in assets.most_common()],['asset_id','count'])
    dump(out/'summary.json',summary|dict(pilot_houses=len(items),pilot_unique_assets=len(assets),pilot_complexity=dict(Counter(r['complexity'] for r,h in items))))

def prepare():
    sys.path.insert(0,str(ROOT/'experiments/E09'));import e09_procthor_inventory as inv
    need(not WORK.exists() or not any(WORK.iterdir()),'workspace not empty; preserve it')
    test=DATA/'test.jsonl.gz'; train=DATA/'train.jsonl.gz';need(test.is_file(),'download official test archive first')
    dev=ROOT/'results/E09/procthor_inventory'; ds=read(dev/'summary.json');need(sha(train)==ds['archive_sha256'],'training archive changed');need((DATA/'source_revision.txt').read_text().strip()==ds['source_revision'],'revision changed')
    need((DATA/'test_source_revision.txt').read_text().strip()==ds['source_revision'],'test revision differs');need(sha(test)==(DATA/'test_SHA256SUMS').read_text().split()[0],'test archive hash mismatch')
    da=read(ROOT/'results/E09/procthor_asset_audit/summary.json');need(sha(DATA/'asset-database.json')==da['asset_sha256'],'asset registry changed')
    # Verify original freeze provenance from original root, before touching test outcomes.
    fz=read(ROOT/'results/E14/fixed_occupant_cost/frozen_manifest.json')
    for p,h in fz['inputs'].items():need(sha(p)==h,'development freeze input changed: '+p)
    code={k:sha(ROOT/'experiments'/p) for k,p in SCRIPTS.items()}
    # Geometry-only screen against the 30 actually used development houses, plus internal deduplication.
    devsig={fingerprint(json.loads(l)['house']) for l in (dev/'pilot_houses.jsonl').read_text().splitlines()}
    records=[];eligible={t:[] for t in TIERS};seen=set();audit=[]
    with gzip.open(test,'rt') as f:
        for i,line in enumerate(f):
            try:
                h=json.loads(line);r,_,_=inv.inspect(h,i+10000);sig=fingerprint(h);status=r['status']
                if status=='ELIGIBLE_TOPOLOGY':
                    if sig in devsig:status='DEVELOPMENT_GEOMETRY_MATCH'
                    elif sig in seen:status='TEST_GEOMETRY_DUPLICATE'
                    else:seen.add(sig);eligible[r['complexity']].append((r,h))
                audit.append(dict(house_index=i+10000,official_test_index=i,screen=status,signature=sig))
            except (ValueError,KeyError,TypeError,AttributeError) as e:
                r=dict(house_index=i+10000,status='REJECTED',error=str(e));audit.append(dict(house_index=i+10000,official_test_index=i,screen='REJECTED',signature=''))
            records.append(r)
    need(len(records)==1000,'expected official 1000-house test split');rng=random.Random(SEED);items=[]
    for t in TIERS:items.extend(rng.sample(eligible[t],min(PER_TIER,len(eligible[t]))))
    need(items,'no eligible test houses');WORK.mkdir(parents=True,exist_ok=True);(WORK/'results').mkdir()
    for p in ('data','experiments','scripts'):symlink(WORK/p,ROOT/p)
    symlink(WORK/'results/E10',ROOT/'results/E10')
    e09=WORK/'results/E09';e09.mkdir();src=e09/'procthor_inventory';summary=dict(split='official_test',official_records=len(records),source_revision=ds['source_revision'],archive_sha256=sha(test),seed=SEED,screen_status=dict(Counter(a['screen'] for a in audit)),limitations='Typed room polygon fingerprint at 1 cm, quarter turns/reflections/translation. Near-duplicate templates not fully excluded. Geometry-only sample; no replacement after selection.')
    inventory_files(src,items,records,summary)
    write(WORK/'geometry_duplicate_audit.csv',audit,['house_index','official_test_index','screen','signature'])
    manifest=dict(code=code,runner_sha256=sha(__file__),test_sha256=sha(test),asset_sha256=da['asset_sha256'],development_freeze_sha256=sha(ROOT/'results/E14/fixed_occupant_cost/frozen_manifest.json'),selected_ids=sorted(r['house_index'] for r,h in items),per_tier=PER_TIER,selection_seed=SEED,mc_seed=SELECT_SEED,replay_seed=REPLAY_SEED,mc_replicates=128,replay_replicates=512,design_seed=2034,random_designs=24)
    dump(WORK/'transfer_manifest.json',manifest)
    execute('asset');execute('nav')
    # Preserve complete screening; E11 requires valid baseline geometry and finite anchors.
    hs={int(r['house_index']):r for r in rows(e09/'procthor_furnished_navigation/house_summary.csv')}; ac={int(r['house_index']):r for r in rows(e09/'procthor_asset_audit/house_coverage.csv')};routes=rows(e09/'procthor_furnished_navigation/routes.csv');by={}
    for r in routes:by.setdefault(int(r['house_index']),[]).append(r)
    coverage=[];kept=[]
    for r,h in items:
        i=r['house_index'];a=hs.get(i,{});rr=by.get(i,[]);reason='INCLUDED'
        if int(ac.get(i,{}).get('unresolved',1)):reason='UNRESOLVED_ASSET'
        elif a.get('status')!='MODELED' or int(a.get('door_issues',1)):reason='GEOMETRY_OR_DOOR_REJECTED'
        elif not rr or any(not all(v.get(k) and math.isfinite(float(v[k])) for k in ('start_x','start_z','goal_x','goal_z')) for v in rr):reason='MISSING_FIXED_ANCHOR'
        elif not any(v['scenario']=='furnished' and v['status']=='PASS' for v in rr):reason='NO_BASELINE_FURNISHED_ROUTE'
        if reason=='INCLUDED':kept.append((r,h))
        coverage.append(dict(house_index=i,official_test_index=i-10000,complexity=r['complexity'],status=reason))
    write(WORK/'housing_coverage.csv',coverage,['house_index','official_test_index','complexity','status']);need(kept,'no transferable houses')
    # All rejected houses stay in screening snapshot. No resampling to replace exclusions.
    if len(kept)!=len(items):
        e09.rename(WORK/'screening_E09');e09.mkdir();inventory_files(src,kept,records,summary);execute('asset');execute('nav')
    dump(WORK/'preparation_summary.json',dict(sampled=len(items),included=len(kept),coverage=dict(Counter(r['status'] for r in coverage)),limitations=summary['limitations']))
    print((WORK/'preparation_summary.json').read_text(),flush=True)

def run(workers):
    m=read(WORK/'transfer_manifest.json');need((WORK/'preparation_summary.json').is_file(),'prepare incomplete')
    for k,p in SCRIPTS.items():need(sha(ROOT/'experiments'/p)==m['code'][k],'frozen script changed '+k)
    need(sha(__file__)==m['runner_sha256'],'runner changed');need(sha(DATA/'test.jsonl.gz')==m['test_sha256'] and sha(DATA/'asset-database.json')==m['asset_sha256'],'dataset changed')
    def complete(folder,marker,key,args=(),bio=False,resume=False):
        p=WORK/folder
        if (p/marker).is_file():print('EXISTS',p,flush=True);return
        need(resume or not p.exists() or not any(p.iterdir()),'partial output; preserve before retry: '+str(p));execute(key,args,bio)
        need((p/marker).is_file(),'missing completion marker '+str(p))
    complete('results/E11/furnished_retrofit','summary.json','retrofit',('--seed',2034,'--random-designs',24))
    tr=read(WORK/'results/E11/furnished_retrofit/manifest.json');dev=read(ROOT/'results/E11/furnished_retrofit/manifest.json');need(tr['designs']==dev['designs'] and tr['levels']==dev['levels'],'candidate bank changed')
    complete('results/E12/furnished_monte_carlo','summary.json','mc',('--seed',SELECT_SEED,'--replicates',128,'--workers',workers),True,True)
    complete('results/E13/furnished_pareto','summary.json','cost')
    need(read(WORK/'results/E13/furnished_pareto/cost_rates.json')['rates']==read(ROOT/'results/E13/furnished_pareto/cost_rates.json')['rates'],'cost assumptions changed')
    complete('results/E14/fixed_occupant_cost','freeze_summary.json','target',('--stage','freeze'),True)
    complete('results/E14/fixed_occupant_cost/replay','summary.json','target',('--stage','replay','--seed',REPLAY_SEED,'--replicates',512,'--workers',workers),True,True)
    # Existing report code labels its fitting pool development; here this is per-new-house selection, not parameter refitting.
    result=dict(preparation=read(WORK/'preparation_summary.json'),optimization=read(WORK/'results/E13/furnished_pareto/summary.json'),replay=read(WORK/'results/E14/fixed_occupant_cost/replay/summary.json'),interpretation='Official held-out ProcTHOR houses, unchanged empirical development participants and simulator; optimize on each new house, freeze decisions, then independent simulation draws. Not independent clinical validation or external housing dataset. Cost comparisons conditional on both strategies reaching target. Per-house scales follow the frozen normalization rule.')
    dump(WORK/'transfer_summary.json',result);print(json.dumps(result,indent=2))

def test():
    def h(dx=0,dz=0,swap=False):
        pp=[(0,0),(2,0),(2,1),(0,1)];return {'rooms':[{'roomType':'Bedroom','floorPolygon':[{'x':(z if swap else x)+dx,'z':(x if swap else z)+dz} for x,z in pp]}]}
    assert fingerprint(h())==fingerprint(h(4,8,True));a=h();a['rooms'][0]['roomType']='Bathroom';assert fingerprint(h())!=fingerprint(a)
    print('[PASS] translation, axis swap, room-type fingerprint checks')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','run']);p.add_argument('--workers',type=int,default=8);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:test()
    elif a.stage=='prepare':prepare()
    elif a.stage=='run':need(a.workers>=1,'workers must be positive');run(a.workers)
    else:p.error('specify --stage or --self-test')
