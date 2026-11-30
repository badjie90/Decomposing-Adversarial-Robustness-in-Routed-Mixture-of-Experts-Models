#!/usr/bin/env python3
"""Paired inference and short, separately timed module-energy benchmark."""
import argparse, csv, hashlib, json, re, subprocess, threading, time
from pathlib import Path
import numpy as np


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()


def parse_power(line):
    m=re.search(r'(?:^|\s)VDD_IN\s+([+-]?\d+(?:\.\d+)?)\s*(mW|W)?(?:\s*/\s*[+-]?\d+(?:\.\d+)?\s*(?:mW|W)?){1,2}(?=\s|$)',line)
    if m is None: return None
    v=float(m[1])/(1 if m[2]=='W' else 1000)
    if v<0: raise ValueError('Negative power')
    return v


class Power:
    def __init__(self,path): self.path=path; self.samples=[]; self.error=None
    def __enter__(self):
        self.p=subprocess.Popen(['tegrastats','--interval','100'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        self.t=threading.Thread(target=self.read,daemon=True); self.t.start()
        try:
            self.wait(time.perf_counter()); return self
        except BaseException:
            self.__exit__(None,None,None); raise
    def read(self):
        try:
            with self.path.open('w') as f:
                for line in self.p.stdout:
                    stamp=time.perf_counter(); f.write(f'{stamp:.9f}\t{line}'); f.flush(); v=parse_power(line)
                    if v is not None: self.samples.append((stamp,v))
        except Exception as e: self.error=e
    def wait(self,stamp):
        deadline=time.perf_counter()+5
        while time.perf_counter()<deadline:
            if self.error or self.p.poll() is not None: raise RuntimeError(f'Power sampler failed: {self.error}')
            if self.samples and self.samples[-1][0]>=stamp: return
            time.sleep(.02)
        raise RuntimeError('No valid bracketing VDD_IN sample')
    def energy(self,start,end):
        self.wait(end); t,p=np.asarray(self.samples).T
        i=np.searchsorted(t,start,side='right')-1; j=np.searchsorted(t,end,side='left')
        if i<0 or j>=len(t) or np.any(np.diff(t[i:j+1])>.5): raise RuntimeError('Telemetry gap or unbracketed window')
        mask=(t>start)&(t<end); assert mask.sum()>=3
        tt=np.r_[start,t[mask],end]; pp=np.interp(tt,t,p)
        return float(np.sum(np.diff(tt)*(pp[:-1]+pp[1:])*.5))
    def __exit__(self,*args):
        if self.p.poll() is None: self.p.terminate()
        try: self.p.wait(timeout=2)
        except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        self.t.join(timeout=2); self.p.stdout.close()
        with self.path.with_suffix('.csv').open('w') as f:
            w=csv.writer(f); w.writerow(['monotonic_seconds','power_w']); w.writerows(self.samples)


def session(graph,profile=False,prefix=None):
    import onnxruntime as ort
    assert 'CUDAExecutionProvider' in ort.get_available_providers()
    so=ort.SessionOptions(); so.enable_profiling=profile
    if prefix: so.profile_file_prefix=str(prefix)
    s=ort.InferenceSession(str(graph),sess_options=so,providers=[('CUDAExecutionProvider',{'use_tf32':'0'}),'CPUExecutionProvider'])
    s.disable_fallback()
    assert s.get_providers()[0]=='CUDAExecutionProvider' and s.get_provider_options()['CUDAExecutionProvider'].get('use_tf32')=='0'
    assert len(s.get_inputs())==1 and s.get_inputs()[0].type=='tensor(float)'
    assert {'probabilities','routing','expert_probabilities'}<=set(o.name for o in s.get_outputs())
    return s


def run_one(s,x): return s.run(['probabilities','routing','expert_probabilities'],{s.get_inputs()[0].name:x})


def benchmark(s,inputs,output,condition,repeats,idle,warm,active):
    rows=[]
    with Power(output/f'power_{condition}.log') as power:
        for rep in range(repeats):
            power.wait(time.perf_counter()); t0=time.perf_counter(); time.sleep(idle); t1=time.perf_counter(); e0=power.energy(t0,t1); idle_w=e0/(t1-t0)
            start=time.perf_counter(); i=0
            while time.perf_counter()-start<warm: run_one(s,inputs[i%len(inputs)]); i+=1
            times=[]; start=time.perf_counter()
            while time.perf_counter()-start<active:
                t=time.perf_counter(); run_one(s,inputs[len(times)%len(inputs)]); times.append((time.perf_counter()-t)*1000)
            end=time.perf_counter(); duration=end-start; e=power.energy(start,end); n=len(times)
            rows.append(dict(condition=condition,repeat=rep+1,n=n,duration_s=duration,mean_host_latency_ms=float(np.mean(times)),p95_host_latency_ms=float(np.percentile(times,95)),throughput_images_s=n/duration,idle_module_power_w=idle_w,active_module_power_w=e/duration,module_energy_per_inference_j=e/n,incremental_module_energy_per_inference_j=(e-idle_w*duration)/n))
            print(condition,'repeat',rep+1,'/',repeats,flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--pack',type=Path,required=True); p.add_argument('--onnx',type=Path,required=True); p.add_argument('--identity',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--benchmark',choices=['none','clean','adv','both'],default='none'); p.add_argument('--repeats',type=int,default=3); p.add_argument('--idle',type=float,default=10); p.add_argument('--warmup',type=float,default=10); p.add_argument('--duration',type=float,default=20); a=p.parse_args()
    assert a.repeats>=1 and min(a.idle,a.warmup,a.duration)>=1
    m=json.loads((a.pack/'pack.json').read_text()); ident=json.loads(a.identity.read_text())
    for k in ('dataset','model','checkpoint_sha256','class_names','expert_names'): assert ident[k]==m[k],f'Model mismatch: {k}'
    assert ident['onnx_sha256']==sha(a.onnx) and ident['input_space'] in ('pixels','imagenet_normalized')
    for k,v in m['files'].items(): assert sha(a.pack/k)==v,f'Bad pack hash: {k}'
    with np.load(a.pack/'desktop.npz',allow_pickle=False) as z: ref={k:z[k] for k in z.files}
    x=np.load(a.pack/'clean.npy',mmap_mode='r'); y=np.load(a.pack/'adv.npy',mmap_mode='r'); assert x.shape==y.shape and x.dtype==y.dtype==np.float32 and len(x)==len(ref['image_ids'])
    assert len(set(ref['image_ids'].tolist()))==len(x)
    mean=np.array([.485,.456,.406],np.float32).reshape(1,3,1,1); std=np.array([.229,.224,.225],np.float32).reshape(1,3,1,1)
    def prepare(z):
        v=np.array(z,dtype=np.float32,order='C',copy=True); return (v-mean)/std if ident['input_space']=='imagenet_normalized' else v
    a.output.mkdir(parents=True,exist_ok=False)
    ps=session(a.onnx,True,a.output/'placement'); run_one(ps,prepare(x[:1])); profile=Path(ps.end_profiling()); events=json.loads(profile.read_text()); providers={}
    for e in events:
        pr=e.get('args',{}).get('provider')
        if e.get('cat')=='Node' and pr: providers[pr]=providers.get(pr,0)+1
    assert providers.get('CUDAExecutionProvider',0)>0,'No profiled CUDA nodes'
    del ps
    s=session(a.onnx); pred={k:[] for k in ('alpha_clean','alpha_adv','probs_CC','probs_AA')}
    for i in range(len(x)):
        c=x[i:i+1]; v=y[i:i+1]; assert np.isfinite(c).all() and np.isfinite(v).all() and min(c.min(),v.min())>=0 and max(c.max(),v.max())<=1
        norm=float(np.max(np.abs(c-v))); assert norm<=m['epsilon']+2e-6 and abs(norm-ref['linf'][i])<=2e-6
        for z,ak,pk in ((c,'alpha_clean','probs_CC'),(v,'alpha_adv','probs_AA')):
            probs,alpha,_=run_one(s,prepare(z)); assert probs.shape==(1,len(m['class_names'])) and alpha.shape==(1,len(m['expert_names']))
            assert np.isfinite(probs).all() and np.isfinite(alpha).all() and (probs>=0).all() and (probs<=1).all() and (alpha>=0).all() and np.allclose(alpha.sum(1),1,atol=1e-6)
            pred[ak].append(alpha[0]); pred[pk].append(probs[0])
        if (i+1)%100==0: print('Paired inference',i+1,'/',len(x),flush=True)
    pred={k:np.asarray(v) for k,v in pred.items()}; pred.update(image_ids=ref['image_ids'],labels=ref['labels'])
    np.savez_compressed(a.output/'jetson.npz',**pred)
    # Fail closed on checkpoint/preprocessing disagreement on the clean cohort.
    parity={k:float(np.max(np.abs(pred[k]-ref[k]))) for k in ('alpha_clean','alpha_adv','probs_CC','probs_AA')}
    clean_pass=all(np.allclose(pred[k],ref[k],atol=2e-5,rtol=2e-4) for k in ('alpha_clean','probs_CC'))
    metadata=dict(pack=m,identity=ident,provider_nodes=providers,provider_options=s.get_provider_options(),max_abs_difference=parity,clean_parity_pass=bool(clean_pass),benchmark_scope='batch-one synchronous ORT, host arrays ready, all three outputs, no attack generation')
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n'); assert clean_pass,'Clean numerical parity failed; investigate before timing'
    rows=[]
    for label,arr in [('clean',x),('adv',y)]:
        if a.benchmark in (label,'both'):
            inputs=[prepare(arr[i:i+1]) for i in range(min(32,len(arr)))]; rows+=benchmark(s,inputs,a.output,label,a.repeats,a.idle,a.warmup,a.duration)
    if rows:
        with (a.output/'benchmark.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        summary={}
        for label in sorted(set(r['condition'] for r in rows)):
            rr=[r for r in rows if r['condition']==label]; summary[label]={k:{'mean':float(np.mean([r[k] for r in rr])),'sd':float(np.std([r[k] for r in rr],ddof=1)) if len(rr)>1 else None} for k in rr[0] if k not in ('condition','repeat')}
        (a.output/'benchmark.json').write_text(json.dumps(summary,indent=2)+'\n')
    (a.output/'COMPLETED.json').write_text(json.dumps({'n_images':len(x),'benchmark_rows':len(rows)})+'\n')
if __name__=='__main__': main()
