#!/usr/bin/env python3
"""Run inside the original revision workspace; no training or model export."""
import argparse, json, hashlib, sys
from pathlib import Path
import numpy as np
import torch


def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',required=True,type=Path); p.add_argument('--raw',required=True,type=Path)
    p.add_argument('--manifest',required=True,type=Path); p.add_argument('--metadata-dir',required=True,type=Path)
    p.add_argument('--run-dir',type=Path); p.add_argument('--sparse-checkpoint',type=Path)
    p.add_argument('--surrogate',type=Path); p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',required=True,type=Path); p.add_argument('--saved-pixels',type=Path,help='NPZ with image_ids, pixels_clean, pixels_adv in unnormalized FP32 [0,1]')
    p.add_argument('--limit',type=int,default=1000,help='Predeclared prefix of original manifest; 1000 for paper cohort')
    a=p.parse_args(); assert 1<=a.limit<=1000; sys.path.insert(0,str(a.workspace.resolve()))
    from revision.run import _stable_seed, _attack_target
    from revision.adapters import load_csa_model
    from revision.sparse_model import load_sparse_model
    from revision.data import PixelDataset, load_metadata
    from revision.attacks import square_attack, hopskipjump_attack
    from revision.surrogates import IndependentSurrogate, transfer_pgd
    m=json.loads(a.raw.with_suffix('.json').read_text()); manifest=json.loads(a.manifest.read_text())
    assert not m.get('smoke') and digest(a.manifest)==m['manifest_sha256']
    assert m['target'] in ('router','fused') and m['seed'] in range(42,47)
    assert m['attack'] in ('hsj','square','transfer_pgd')
    assert any(abs(m['epsilon']-e)<1e-10 for e in (2/255,4/255,8/255,.09))
    if m['attack']!='transfer_pgd': assert m['query_budget']==1000
    else: assert m['surrogate_acquisition_n']==2000 and m['pgd_steps']==100 and m['pgd_restarts']==3
    if m['model']=='csa':
        assert a.run_dir is not None
        model,info=load_csa_model(m['dataset'],str(a.run_dir),str(a.metadata_dir),a.device)
    else:
        assert m['model']=='sparse' and a.sparse_checkpoint is not None
        model,info=load_sparse_model(str(a.sparse_checkpoint),a.device)
    assert info['checkpoint_sha256']==m['checkpoint_sha256'], 'Wrong target checkpoint'
    _,bundle=load_metadata(m['dataset'],str(a.metadata_dir),None)
    ds=PixelDataset(manifest['rows'],info['image_size'],m['dataset'],bundle)
    keys=('image_ids','labels','alpha_clean','alpha_adv','probs_CC','probs_AA','linf','queries')
    with np.load(a.raw,allow_pickle=False) as z: old={k:z[k] for k in keys}
    assert len(ds)==1000 and ds.image_ids==manifest['image_ids']==old['image_ids'].tolist()
    n=a.limit; old={k:v[:n] for k,v in old.items()}
    surrogate=None
    if m['attack']=='transfer_pgd' and a.saved_pixels is None:
        assert a.surrogate is not None, 'Supply the original trained surrogate checkpoint'
        ck=torch.load(a.surrogate,map_location='cpu',weights_only=True)
        d=ck['diagnostics']; assert d['seed']==m['seed'] and d['N']==2000 and d['target_kind']==m['target']
        surrogate=IndependentSurrogate(**ck['config']).to(a.device).eval(); surrogate.load_state_dict(ck['model']); surrogate.target_kind=m['target']
    saved=np.load(a.saved_pixels,allow_pickle=False) if a.saved_pixels else None
    if saved is not None: assert np.array_equal(saved['image_ids'][:n],old['image_ids'])
    # Avoid decompressing NPZ members once per image.
    sc=saved['pixels_clean'] if saved is not None else None; sa=saved['pixels_adv'] if saved is not None else None
    a.output.mkdir(parents=True,exist_ok=False)
    shape=(n,3,info['image_size'],info['image_size'])
    clean=np.lib.format.open_memmap(a.output/'clean.npy',mode='w+',dtype='float32',shape=shape)
    adv=np.lib.format.open_memmap(a.output/'adv.npy',mode='w+',dtype='float32',shape=shape)
    ref={k:[] for k in ('alpha_clean','alpha_adv','probs_CC','probs_AA','linf','queries')}
    target=_attack_target(model,m['target']); params=m.get('attack_parameters',{})
    for i in range(n):
        item=ds[i]; x=item['image'].unsqueeze(0).to(a.device,dtype=torch.float32)
        assert np.array_equal(item['labels'].numpy(),old['labels'][i])
        seed=_stable_seed(m['seed'],item['image_id']); eps=m['epsilon']
        if saved is not None:
            assert sc.dtype==sa.dtype==np.float32 and np.array_equal(sc[i],x[0].cpu().numpy())
            xa=torch.from_numpy(sa[i:i+1]).to(a.device); q=int(old['queries'][i])
        elif m['attack']=='square':
            r=square_attack(target,x,epsilon=eps,query_budget=1000,target_kind=m['target'],seed=seed,checkpoints=(1000,),p_init=params['square_p_init'],schedule_queries=max(m['query_checkpoints']),stop_on_success=False); xa=r.x_adv.to(a.device); q=r.queries
        elif m['attack']=='hsj':
            r=hopskipjump_attack(target,x,epsilon=eps,query_budget=1000,target_kind=m['target'],seed=seed,checkpoints=(1000,),**{k.removeprefix('hsj_'):v for k,v in params.items() if k.startswith('hsj_')}); xa=r.x_adv.to(a.device); q=r.queries
        else:
            r=transfer_pgd(surrogate,x,epsilon=eps,steps=m['pgd_steps'],restarts=m['pgd_restarts'],seed=seed,target_kind=m['target']); xa=r.x_adv.to(a.device); q=r.queries
        norm=float((xa-x).abs().max()); assert torch.isfinite(xa).all() and float(xa.min())>=0 and float(xa.max())<=1 and norm<=eps+2e-6
        clean[i]=x[0].cpu().numpy(); adv[i]=xa[0].detach().cpu().numpy()
        with torch.no_grad():
            c=model.forward_components(x); v=model.forward_components(xa)
        for k,t in [('alpha_clean',c['alpha']),('alpha_adv',v['alpha']),('probs_CC',c['fused_logits'].sigmoid()),('probs_AA',v['fused_logits'].sigmoid())]: ref[k].append(t[0].cpu().numpy())
        ref['linf'].append(norm); ref['queries'].append(q)
        if (i+1)%50==0: print(i+1,'/',n,flush=True)
    clean.flush(); adv.flush(); ref={k:np.asarray(v) for k,v in ref.items()}; ref.update(image_ids=old['image_ids'],labels=old['labels'])
    checks={k:float(np.max(np.abs(ref[k]-old[k]))) for k in ('alpha_clean','alpha_adv','probs_CC','probs_AA','linf','queries')}
    match=all(np.allclose(ref[k],old[k],atol=2e-5,rtol=2e-4) for k in ('alpha_clean','alpha_adv','probs_CC','probs_AA','linf')) and np.array_equal(ref['queries'],old['queries'])
    np.savez_compressed(a.output/'desktop.npz',**ref)
    meta={k:m.get(k) for k in ('dataset','model','architecture','attack','target','epsilon','seed','query_budget','surrogate_acquisition_n','checkpoint_sha256','manifest_sha256','class_names','expert_names')}
    meta.update(n_images=n,source='saved_pixels' if saved is not None else 'desktop_regeneration',archived_output_match=bool(match),archived_max_abs_error=checks,raw_sha256=digest(a.raw),surrogate_sha256=digest(a.surrogate) if a.surrogate else None,files={k:digest(a.output/k) for k in ('clean.npy','adv.npy','desktop.npz')})
    (a.output/'pack.json').write_text(json.dumps(meta,indent=2)+'\n'); print('Pack complete; archived output match:',match)
if __name__=='__main__': main()
