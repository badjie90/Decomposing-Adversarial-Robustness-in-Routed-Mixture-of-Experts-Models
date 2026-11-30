#!/usr/bin/env bash
# Separate native TensorRT measurement, NOT the ORT energy benchmark.
set -euo pipefail
model=${1:?model.onnx}; identity=${2:?identity.json}; pack=${3:?pack directory}; out=${4:?new output directory}; condition=${5:-adv}
[[ "$condition" == clean || "$condition" == adv ]]
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
[[ -x "$TRTEXEC" ]] || TRTEXEC=$(command -v trtexec)
mkdir "$out"
"$TRTEXEC" --help > "$out/trtexec_help.txt" 2>&1
python - "$model" "$identity" "$pack" "$out" "$condition" <<'PY'
import sys,json,hashlib
from pathlib import Path
import numpy as np
model,ident,pack,out,condition=sys.argv[1:]; ident=json.loads(Path(ident).read_text()); p=Path(pack); m=json.loads((p/'pack.json').read_text())
for k in ('dataset','model','checkpoint_sha256','class_names','expert_names'): assert m[k]==ident[k]
with open(model,'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==ident['onnx_sha256']
with open(p/(condition+'.npy'),'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==m['files'][condition+'.npy']
x=np.array(np.load(p/(condition+'.npy'),mmap_mode='r')[:1],dtype=np.float32,order='C')
assert x.shape==(1,3,224,224)
if ident['input_space']=='imagenet_normalized': x=(x-np.array([.485,.456,.406],np.float32)[None,:,None,None])/np.array([.229,.224,.225],np.float32)[None,:,None,None]
else: assert ident['input_space']=='pixels'
x.tofile(Path(out)/'input.bin')
PY
# Requires graph input name image; this is the original kit/export_matching contract.
# Static batch-one export does not require optimization profiles.
"$TRTEXEC" --onnx="$model" --saveEngine="$out/model.engine" --noTF32 --skipInference > "$out/build.log" 2>&1
for rep in 1 2 3; do
 "$TRTEXEC" --loadEngine="$out/model.engine" --loadInputs="image:$out/input.bin" --warmUp=5000 --duration=10 --iterations=1 --exportTimes="$out/times_$rep.json" > "$out/run_$rep.log" 2>&1
 grep 'GPU Compute Time' "$out/run_$rep.log" || true
done
