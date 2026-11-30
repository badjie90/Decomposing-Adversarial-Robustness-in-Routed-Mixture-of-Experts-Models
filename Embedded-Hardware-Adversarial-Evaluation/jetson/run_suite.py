"""Run staged packs sequentially on Jetson, then generate a paired comparison."""
import argparse,json,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--packs',required=True,type=Path); p.add_argument('--models',required=True,type=Path,help='dataset/model.onnx and dataset/identity.json'); p.add_argument('--results',required=True,type=Path); p.add_argument('--benchmark-all-budgets',action='store_true'); p.add_argument('--no-benchmark',action='store_true'); p.add_argument('--compare',action='store_true',help='Compute bootstrap here instead of on local computer'); a=p.parse_args()
    items=[]
    for path in a.packs.glob('*/pack.json'):
        m=json.loads(path.read_text()); assert m['model']=='csa' and m['target']=='router'; items.append((m,path.parent))
    assert items,'No packs found'; clean_done=set(); pairs=[]
    for m,pack in sorted(items,key=lambda v:(v[0]['dataset'],v[0]['seed'],abs(v[0]['epsilon']-8/255)>1e-10,v[0]['attack'],v[0]['epsilon'])):
        dataset=m['dataset']; root=a.models/dataset; out=a.results/pack.name
        mode='none'
        if not a.no_benchmark and m['seed']==42 and (a.benchmark_all_budgets or abs(m['epsilon']-8/255)<1e-10):
            mode='both' if dataset not in clean_done else 'adv'; clean_done.add(dataset)
        if out.exists():
            assert (out/'COMPLETED.json').is_file(),f'Partial output: {out}; preserve/rename before retry'
            meta=json.loads((out/'metadata.json').read_text()); assert meta['pack']==m and meta['identity']==json.loads((root/'identity.json').read_text())
            count=json.loads((out/'COMPLETED.json').read_text())['benchmark_rows']; assert count=={'none':0,'adv':3,'both':6}[mode],f'Benchmark plan changed: {out}; use new results directory'
            print('Verified completed metadata:',out)
        else:
            subprocess.run([sys.executable,str(Path(__file__).with_name('evaluate.py')),'--pack',str(pack),'--onnx',str(root/'model.onnx'),'--identity',str(root/'identity.json'),'--output',str(out),'--benchmark',mode],check=True)
        pairs+=['--pair',str(pack),str(out)]
    if a.compare:
        subprocess.run([sys.executable,str(Path(__file__).with_name('compare.py')),*pairs,'--output',str(a.results/'comparison.csv')],check=True)
if __name__=='__main__': main()
