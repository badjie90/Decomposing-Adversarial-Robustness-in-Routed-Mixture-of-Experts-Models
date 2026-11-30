"""Only if the existing ONNX is a different checkpoint. Output OUTSIDE this kit."""
import argparse, sys, json, hashlib
from pathlib import Path
import torch

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--workspace',type=Path,required=True); p.add_argument('--pack',type=Path,required=True); p.add_argument('--metadata-dir',required=True); p.add_argument('--run-dir',required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    sys.path.insert(0,str(a.workspace.resolve())); from revision.adapters import load_csa_model
    m=json.loads((a.pack/'pack.json').read_text()); assert m['model']=='csa'
    model,info=load_csa_model(m['dataset'],a.run_dir,a.metadata_dir,'cpu'); assert info['checkpoint_sha256']==m['checkpoint_sha256']
    class Wrapper(torch.nn.Module):
        def __init__(self,model): super().__init__(); self.model=model
        def forward(self,image):
            o=self.model.forward_components(image); return o['fused_logits'].sigmoid(),o['alpha'],o['expert_logits'].sigmoid()
    a.output.mkdir(parents=True,exist_ok=False); graph=a.output/'model.onnx'
    torch.onnx.export(Wrapper(model).eval(),torch.zeros(1,3,info['image_size'],info['image_size']),str(graph),input_names=['image'],output_names=['probabilities','routing','expert_probabilities'],opset_version=17,dynamo=False)
    (a.output/'identity.json').write_text(json.dumps(dict(checkpoint_sha256=info['checkpoint_sha256'],onnx_sha256=sha(graph),input_space='pixels',dataset=m['dataset'],model=m['model'],class_names=m['class_names'],expert_names=m['expert_names']),indent=2)+'\n')
if __name__=='__main__': main()
