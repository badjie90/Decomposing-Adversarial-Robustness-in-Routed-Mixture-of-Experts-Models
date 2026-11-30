"""Paired image bootstrap across matching runs; no further model inference."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from metrics import bootstrap_weights, weighted_prediction_metrics, summarize_runs


def values(d,w):
    c,a=d['alpha_clean'],d['alpha_adv']; pc,pa=d['probs_CC'],d['probs_AA']; y=d['labels']; mass=w.sum(1)
    clean=weighted_prediction_metrics(y,pc,w); adv=weighted_prediction_metrics(y,pa,w)
    return {'route_asr':w@(c.argmax(1)!=a.argmax(1)).astype(float)/mass,'routing_l1_shift':w@np.abs(a-c).sum(1)/mass,'clean_macro_f1':clean['macro_f1'],'adv_macro_f1':adv['macro_f1'],'delta_full_f1':clean['macro_f1']-adv['macro_f1'],'adv_map':adv['map'],'adv_macro_auroc':adv['macro_auroc']}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--pair',nargs=2,action='append',default=[],metavar=('PACK','RESULT')); p.add_argument('--output',type=Path,required=True); p.add_argument('--bootstrap',type=int,default=5000); p.add_argument('--packs',type=Path); p.add_argument('--results',type=Path); a=p.parse_args(); assert a.bootstrap>0
    if a.packs or a.results:
        assert a.packs and a.results and not a.pair
        a.pair=[(str(p.parent),str(a.results/p.parent.name)) for p in sorted(a.packs.glob('*/pack.json'))]
    assert a.pair, 'Provide --pair or --packs and --results'
    groups={}
    for pack,result in a.pair:
        pack,result=Path(pack),Path(result); assert (result/'COMPLETED.json').exists(); m=json.loads((pack/'pack.json').read_text()); meta=json.loads((result/'metadata.json').read_text()); assert meta['pack']==m and meta['clean_parity_pass']
        key=tuple(m[k] for k in ('dataset','model','attack','target','epsilon','query_budget','surrogate_acquisition_n','checkpoint_sha256','manifest_sha256')); groups.setdefault(key,[]).append((m,pack,result))
    rows=[]
    for key,items in groups.items():
        points={}; boots={}; ids0=None; y0=None; seeds=[]
        for m,pack,result in sorted(items,key=lambda t:t[0]['seed']):
            assert m['seed'] not in seeds; seeds.append(m['seed'])
            with np.load(pack/'desktop.npz',allow_pickle=False) as z: d={k:z[k] for k in z.files}
            with np.load(result/'jetson.npz',allow_pickle=False) as z: j={k:z[k] for k in z.files}
            assert np.array_equal(d['image_ids'],j['image_ids']) and np.array_equal(d['labels'],j['labels'])
            if ids0 is None: ids0=d['image_ids']; y0=d['labels']; w=bootstrap_weights(len(ids0),a.bootstrap,20261029)
            assert np.array_equal(ids0,d['image_ids']) and np.array_equal(y0,d['labels'])
            dp=values(d,np.ones((1,len(ids0)))); jp=values(j,np.ones((1,len(ids0)))); db=values(d,w); jb=values(j,w)
            for k in dp:
                for label,pt,bt in [('desktop',dp[k],db[k]),('jetson',jp[k],jb[k]),('jetson_minus_desktop',jp[k]-dp[k],jb[k]-db[k])]:
                    points.setdefault((k,label),[]).append(float(pt[0])); boots.setdefault((k,label),[]).append(bt)
            # Paired platform agreement for clean and adversarial decisions.
            for condition,ak,pk in [('clean','alpha_clean','probs_CC'),('adv','alpha_adv','probs_AA')]:
                for metric,v in [('route_agreement',(d[ak].argmax(1)==j[ak].argmax(1)).astype(float)),('label_agreement',((d[pk]>=.5)==(j[pk]>=.5)).mean(1)),('probability_mae',np.abs(d[pk]-j[pk]).mean(1))]:
                    k=(condition+'_'+metric,'platform_agreement'); points.setdefault(k,[]).append(float(v.mean())); boots.setdefault(k,[]).append(w@v/w.sum(1))
        for (metric,platform),pts in points.items():
            est=summarize_runs(np.asarray(pts),np.stack(boots[(metric,platform)])); row=dict(zip(('dataset','model','attack','target','epsilon','query_budget','acquisition_n','checkpoint_sha256','manifest_sha256'),key)); row.update(metric=metric,platform=platform,n_images=len(ids0),seeds=';'.join(map(str,seeds)),all_archived_outputs_match=all(m['archived_output_match'] for m,_,_ in items),**vars(est)); rows.append(row)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
