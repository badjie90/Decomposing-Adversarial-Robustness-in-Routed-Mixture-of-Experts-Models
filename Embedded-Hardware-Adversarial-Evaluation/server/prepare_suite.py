"""Select archived runs by metadata, then prepare matched FP32 replay packs."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--workspace',required=True,type=Path); p.add_argument('--results',required=True,type=Path); p.add_argument('--output',required=True,type=Path); p.add_argument('--bdd-metadata',required=True,type=Path); p.add_argument('--nu-metadata',required=True,type=Path); p.add_argument('--device',default='cuda:0'); p.add_argument('--seeds',nargs='+',type=int,default=[42]); p.add_argument('--primary-only',action='store_true'); p.add_argument('--limit',type=int,default=1000); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    assert len(set(a.seeds))==len(a.seeds) and set(a.seeds)<=set(range(42,47)) and 1<=a.limit<=1000
    a.workspace=a.workspace.resolve(); a.results=a.results.resolve(); a.output=a.output.resolve()
    manifests={digest(q):q for q in (a.results/'manifests').glob('*.json')}; jobs={}
    eps=[8/255] if a.primary_only else [2/255,4/255,8/255,.09]
    for q in (a.results/'raw_runs').glob('*.json'):
        m=json.loads(q.read_text());
        if m.get('model')!='csa' or m.get('target')!='router' or m.get('smoke') or m.get('seed') not in a.seeds: continue
        attack=m.get('attack'); dataset=m.get('dataset'); e=next((v for v in eps if abs(v-m.get('epsilon',-1))<1e-10),None)
        if dataset not in ('bdd100k','nuimages') or attack not in ('hsj','square','transfer_pgd') or e is None: continue
        if attack=='transfer_pgd' and m.get('surrogate_acquisition_n')!=2000: continue
        if attack!='transfer_pgd' and m.get('query_budget')!=1000: continue
        key=(dataset,attack,e,m['seed']); assert key not in jobs, f'Duplicate {key}'
        ck=Path(m['checkpoint_path']); ck=ck if ck.is_absolute() else a.workspace/ck
        assert ck.name=='best.pt' and ck.is_file() and q.with_suffix('.npz').is_file()
        cmd=[sys.executable,str(Path(__file__).with_name('prepare.py')),'--workspace',str(a.workspace),'--raw',str(q.with_suffix('.npz')),'--manifest',str(manifests[m['manifest_sha256']]),'--metadata-dir',str((a.bdd_metadata if dataset=='bdd100k' else a.nu_metadata).resolve()),'--run-dir',str(ck.parent.parent),'--device',a.device,'--limit',str(a.limit),'--output',str(a.output/q.stem)]
        if attack=='transfer_pgd':
            s=Path(m['surrogate_checkpoint']); s=s if s.is_absolute() else a.workspace/s; assert s.is_file(); cmd+=['--surrogate',str(s)]
        jobs[key]=cmd
    expected={(d,t,e,s) for d in ('bdd100k','nuimages') for t in ('hsj','square','transfer_pgd') for e in eps for s in a.seeds}; assert set(jobs)==expected, f'Missing runs: {expected-set(jobs)}'
    for key,cmd in sorted(jobs.items()):
        print(key,flush=True)
        if a.dry_run: print(' '.join(cmd)); continue
        out=Path(cmd[cmd.index('--output')+1]);
        if out.exists():
            if not (out/'pack.json').is_file(): raise RuntimeError(f'Partial pack: {out}; preserve/rename before retry')
            m=json.loads((out/'pack.json').read_text()); assert m['n_images']==a.limit and m['raw_sha256']==digest(Path(cmd[cmd.index('--raw')+1])) and all(digest(out/k)==v for k,v in m['files'].items()); print('Verified existing pack'); continue
        subprocess.run(cmd,check=True,cwd=a.workspace)
if __name__=='__main__': main()
