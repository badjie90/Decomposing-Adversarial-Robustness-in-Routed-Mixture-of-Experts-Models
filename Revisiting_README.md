# Controlled adversarial evaluation of routed MoE models

This repository contains the implementation for **Controlled Evaluation of Routing and Prediction Failures in Driving Mixture-of-Experts Models**. It evaluates image-level object presence on BDD100K and nuImages using CSA-GMoE and a custom sparse token-routed MoE.

The experiments compare router-targeted and fused-output-targeted Square, HopSkipJump, and transfer-PGD attacks. Four paired evaluations combine clean or adversarial expert features with clean or adversarial routing. The first letter denotes the feature state and the second denotes routing. Thus, CC is clean inference, AA is attacked inference, and AC restores clean routing on attacked features.

The repository also documents a supplementary embedded evaluation of CSA-GMoE under clean and adversarial inputs. Section 9 describes the deployment workflow.

The sparse model is not V-MoE or Switch. The interventions separate routing from combined encoder and expert corruption. They do not isolate individual experts or establish a causal effect of condition supervision.

## Repository contents

| Directory | Contents |
| --- | --- |
| `revision/` | Attack implementations, models, metrics, training, queues, and reporting |
| `baseline/` | CSA-GMoE architecture and original metadata helpers |
| `scripts/` | Data preparation, checkpoint installation, execution, and paper plots |
| `configs/` | Protocol, recorded model configurations, and local path template |
| `data/splits/` | Ordered split identifiers and label checksums |
| `data/manifests/` | The exact 1,000 evaluation image IDs for each dataset |
| `reference_results/` | Reported aggregate tables and three selected figures |
| `artifacts/checkpoints.json` | Checkpoint identities, SHA-256 checksums, and installation paths |
| `tests/` | Metric, attack, data, and checkpoint checks |
| `Jetson-Adversarial-Evaluation/` (companion package) | Replay preparation, ONNX export, embedded evaluation and paired reporting |

The completed release checks are recorded in [validation notes](docs/VALIDATION.md). Run `sha256sum -c SHA256SUMS` to verify the prepared source files before changing them.

Images, annotations, weights, response banks, and raw attack outputs are excluded from Git. Selected weights are packaged separately as `checkpoints.tar.gz`.

## 1. Install the environment

Use Linux, Python 3.9.25, and a CUDA-capable GPU for the full experiment. The recorded environment used PyTorch 2.8.0 with CUDA 12.8. CPU execution supports tests, figure generation, and the bounded model checks.

Run all commands from the repository root after downloading or cloning it.

```bash
conda create -n moe-eval python=3.9.25 pip -y
conda activate moe-eval
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pytest -q
```

Choose a compatible CUDA wheel if the server cannot use CUDA 12.8. Record that change when comparing results. The supported installation commands are listed in the [PyTorch version documentation](https://pytorch.org/get-started/previous-versions/).

Install `tmux` through the server package manager if needed. Reserve at least 250 GiB for generated experiment outputs, in addition to the datasets. Query snapshots retain internal tensors and account for much of this storage. Runtime depends on the hardware and attack success pattern.

## 2. Obtain the datasets and configure paths

Download the images and annotations from the [BDD100K provider](https://bdd-data.berkeley.edu/) and [nuImages provider](https://www.nuscenes.org/nuimages). Follow their access terms. The preparation code reads the annotation JSON files directly and does not require the nuImages SDK.

```bash
cp configs/paths.example.env configs/paths.env
```

Edit `configs/paths.env` to set the two dataset roots. This local file is excluded from Git. Optional output and metadata paths use repository-relative defaults. Exported environment variables take precedence over this file. Run `source scripts/common.sh` after configuration to load the paths for Python commands. The expected layout is

```text
bdd100k/
  images/100k/train/
  images/100k/val/
  labels/det_v2_train_release.json
  labels/det_v2_val_release.json
nuimages/
  samples/
  v1.0-train/
  v1.0-val/
```

The BDD100K files must be the detection annotations. nuImages requires its official training and validation images and metadata. Its official validation partition supplies the fixed evaluation pool in this experiment. See [dataset details](docs/DATA.md) for alternative directory layouts.

## 3. Reconstruct the exact metadata

```bash
source scripts/common.sh
python scripts/prepare_data.py prepare --dataset bdd100k \
  --output-dir "$BDD_METADATA" \
  --image-root "$BDD_IMAGE_ROOT" \
  --bdd-train-labels "$BDD_IMAGE_ROOT/labels/det_v2_train_release.json" \
  --bdd-val-labels "$BDD_IMAGE_ROOT/labels/det_v2_val_release.json"
python scripts/prepare_data.py prepare --dataset nuimages \
  --output-dir "$NUIMAGES_METADATA" \
  --image-root "$NUIMAGES_IMAGE_ROOT"
```

If the nuImages tables are inside `nuimages-metadata/`, add

```bash
--nu-train-version nuimages-metadata/v1.0-train \
--nu-val-version nuimages-metadata/v1.0-val
```

The preparation script checks every required image, preserves the released split order, and verifies label checksums. It stops when images, labels, or mappings differ. Outputs use the configured metadata directories, which default to `data/metadata/`, and include `preparation_audit.json`.

| Dataset | Training | Validation used for selection | Fixed test pool |
| --- | ---: | ---: | ---: |
| BDD100K | 62,877 | 6,986 | 10,000 |
| nuImages | 60,552 | 6,727 | 16,445 |

The historical BDD100K metadata has 16,986 validation rows, including all 10,000 fixed-test images. Preparation preserves that metadata for traceability. The revised training scripts remove the overlap before checkpoint selection. Use `scripts/01_train_bdd_csa.sh` for BDD100K training, not the legacy baseline training command.

## 4. Install the selected checkpoints

Obtain `checkpoints.tar.gz` from the asset location published by the repository authors. Place it outside the source tree, then run

```bash
source scripts/common.sh
python scripts/install_checkpoints.py /path/to/checkpoints.tar.gz \
  --output-dir "$OUTPUT_DIR"
```

The installer verifies archive and member checksums, then installs all four models under `$OUTPUT_DIR/models/`, which defaults to `results/models/`. It accepts identical existing files and refuses to replace different checkpoints. The released tensors match the evaluated models. Optimizer state and machine-specific embedded configuration were removed, so serialized file hashes differ from the originals. Both hashes are recorded in the checkpoint manifest.

Using the selected weights reproduces evaluation without retraining. To reproduce training instead, follow [the training procedure](docs/TRAINING.md). Retraining may produce different selected weights. Do not mix results from different checkpoints in one output directory.

## 5. Install the fixed evaluation cohorts

```bash
source scripts/common.sh
python scripts/install_manifests.py --dataset bdd100k
python scripts/install_manifests.py --dataset nuimages
bash scripts/00_preflight.sh
bash scripts/09_smoke_models.sh cpu
```

Use `bash scripts/00_preflight.sh --cpu` on a machine without CUDA. The bounded model check uses one image and four Square queries per model. It checks that CC and AA reproduce native inference and does not start the full experiment.

The installed manifests contain exactly 1,000 images each. All attacks and both models reuse these IDs and their order. The release stores identifiers only. Installation joins them to the locally reconstructed labels and image paths. Do not replace these manifests with newly sampled cohorts when reproducing the reported tables.

## 6. Run the attack queues in tmux

Start a tmux session from the repository root with the environment active.

```bash
tmux new-session -s moe-evaluation
conda activate moe-eval
source scripts/common.sh
bash scripts/08_run_all_queues.sh 0 1 2
```

For one GPU, use `bash scripts/08_run_all_queues.sh 0`. The script runs the following queues sequentially and assigns one worker to each supplied GPU. It audits each queue before advancing.

| Queue | Model | Scheduled rows |
| --- | --- | ---: |
| `primary` | CSA-GMoE | 30 |
| `controls` | CSA-GMoE | 30 |
| `transfer-scaling` | CSA-GMoE | 120 |
| `sparse-primary` | Custom sparse MoE | 30 |
| `sparse-controls` | Custom sparse MoE | 30 |
| `sensitivity` | CSA-GMoE | 240 |

These 480 scheduled rows contain 400 distinct runs. Overlapping conditions reuse completed artifacts. Direct attacks additionally produce 800 query snapshots.

Detach with **Ctrl-b**, then **d**. You can close the laptop after detaching. The server must remain running. Reconnect with

```bash
tmux attach -t moe-evaluation
```

The paths below assume the default `OUTPUT_DIR=results`. With an override, generated files use that directory instead. Progress logs are under `$OUTPUT_DIR/logs/`. An ended tmux session does not establish successful completion. The final queue audit must pass. Do not launch a second queue on GPUs already used by the first.

To run only one phase, use the detached worker launcher

```bash
bash scripts/04_generate_jobs.sh primary csa
bash scripts/05_launch_workers.sh "$OUTPUT_DIR/jobs/primary_csa.tsv" 0 1 2
```

For this route, wait for completion and audit it before launching the next phase.

```bash
bash scripts/07_audit_jobs.sh "$OUTPUT_DIR/jobs/primary_csa.tsv"
```

After an interruption, rerun the same queue command. Workers skip complete artifact families. They move partial outputs to `results/failed_artifacts/` before retrying. A changed checkpoint, cohort, or protocol requires a separate output directory.

## 7. Regenerate metrics and figures

After all queues pass, run reporting inside tmux

```bash
tmux new-session -s moe-report
conda activate moe-eval
source scripts/common.sh
bash scripts/06_report.sh
python scripts/generate_tables.py --tables-dir "$OUTPUT_DIR/tables" \
  --output-dir "$OUTPUT_DIR/paper/Tables"
python scripts/generate_figures.py --tables-dir "$OUTPUT_DIR/tables" \
  --output-dir "$OUTPUT_DIR/paper/Figures"
```

The report recomputes metrics and 5,000 paired image bootstrap replicates from `results/raw_runs/` and `results/query_budgets/`. Aggregate tables alone cannot recompute those intervals. Selected manuscript tables and figures are written under `results/paper/`.

To regenerate only the selected paper displays from the included aggregate results, run

```bash
python scripts/generate_tables.py
python scripts/generate_figures.py
```

This shorter route requires no datasets, checkpoints, GPU, or new attacks. It reproduces displays from stored statistics rather than recomputing the statistics.

## 8. Check the reproduced outputs

`results/tables/metrics_summary.csv` contains means, between-run sample SD, bootstrap bounds, and valid replicate counts. `matched_target_contrasts.csv` reports paired attack-objective contrasts. `query_budget_results.csv` and `surrogate_scaling_results.csv` report query and acquisition scaling.

For router-targeted Square at `8/255` and 1,000 queries, the reported values are

| Dataset | Route ASR | AA macro F1 | AC minus AA macro F1 |
| --- | ---: | ---: | ---: |
| BDD100K | 1.0000 | 0.7156 | 0.0116 |
| nuImages | 0.9940 | 0.5694 | 0.0472 |

These values are reference results, not universal acceptance tolerances. Check image IDs, checkpoint identity, seeds, budgets, library versions, and raw validity checks before interpreting a discrepancy. GPU kernels and hardware can change numerical outcomes.

The transfer implementation stores acquisition images in float16. The worker that creates a bank trains from the freshly acquired float32 images. Later workers load the stored float16 images. Bank creation order can therefore change surrogate training and transfer results. This release preserves the evaluated implementation.

## 9. Reproduce the embedded hardware evaluation

The embedded study evaluates the same fitted CSA-GMoE checkpoints on an NVIDIA Jetson Orin Nano using fixed clean and adversarial inputs. It does not train models or generate adaptive attacks on the device. It is separate from the full 1,000-image, five-seed GPU evaluation in Sections 1–8.

### 9.1. Deployment protocol and prerequisites

| Setting | Recorded configuration |
| --- | --- |
| GPU server | NVIDIA RTX A6000, 48 GB GPU memory; Python 3.9.25, PyTorch 2.8.0, CUDA 12.8 |
| Embedded device | NVIDIA Jetson Orin Nano Developer Kit, 8 GB, 15 W power mode |
| Device software | Jetson Linux L4T 39.2.1, Python 3.12, CUDA 13.2, cuDNN 9.20, NumPy 1.26.4, ONNX Runtime GPU 1.28.0 |
| Inference | ONNX opset 17, FP32, batch size 1, CUDAExecutionProvider, TF32 disabled |
| Cohorts | 100 images per dataset, stratified by clean dominant route |
| Attacks | Router-targeted HSJ, Square, transfer-PGD; seed 42; pixel-space Linf epsilon 8/255 |
| Attack budgets | 1,000 direct queries; transfer surrogate acquisition size 2,000, 100 PGD steps, 3 restarts |
| Hardware benchmark | Three repetitions per condition; 10 s idle, 10 s warmup, 20 s active; 100 ms power sampling |

Obtain the companion `Jetson-Adversarial-Evaluation.zip` from the authors and extract it in the repository root. The package contains server preparation/export scripts and Jetson inference, telemetry and comparison scripts. It does not contain model weights, datasets or attack pixels. Complete Sections 1–6 first, or obtain the matching raw run artifacts and trained transfer surrogates from the authors. The aggregate reference tables alone cannot reconstruct adversarial pixels.

```bash
source scripts/common.sh
WORK="$PWD"
RES="$OUTPUT_DIR"
KIT="$WORK/Jetson-Adversarial-Evaluation"
BDD="$BDD_METADATA"
NU="$NUIMAGES_METADATA"
PACKS="$WORK/jetson_adversarial_packs_n100"
MODELS="$WORK/adversarial_models"
(cd "$KIT" && sha256sum -c SHA256SUMS)
```

Use absolute paths for these variables. The companion scripts were originally used in the authors' experiment workspace. Their archived run JSON files must resolve to the actual checkpoints and surrogates, and their manifest and checkpoint hashes must agree with the files being loaded. The public release reserializes selected checkpoints, so original archived hashes may differ from the installed release checkpoint hashes. For a fresh reproduction, generate the primary raw runs with the installed checkpoints and use their associated manifests and surrogates. Do not edit hashes to bypass validation or mix archived and newly generated artifacts.

### 9.2. Construct the fixed deployment cohorts on the GPU server

Use the released deployment cohort JSON files if available. Otherwise reconstruct the route-stratified cohorts from the seed-42 router-targeted HSJ archives. Select independently within each clean dominant-route stratum without replacement, using sampling seed 20261130. The quotas are `[48, 37, 15]` for BDD100K and `[18, 22, 60]` for nuImages. Preserve manifest order after selection. The following reconstruction uses a separate NumPy generator per dataset; verify the resulting IDs against the authors' cohort files before claiming exact reproduction, since the original complete sampling script is not included in the companion archive.

```bash
python - <<'PY'
import json, os
from pathlib import Path
import numpy as np

root = Path(os.environ.get('OUTPUT_DIR', 'results'))
output = Path('jetson_cohorts')
output.mkdir(exist_ok=True)
for dataset, quotas in {'bdd100k': [48,37,15], 'nuimages': [18,22,60]}.items():
    manifest = json.loads((root/'manifests'/f'{dataset}_n1000_seed20261029.json').read_text())
    raw = root/'raw_runs'/f'{dataset}__csa__hsj__target-router__eps-0p03137255__seed-42.npz'
    with np.load(raw, allow_pickle=False) as z:
        ids = z['image_ids']
        routes = z['alpha_clean'].argmax(axis=1)
    assert ids.tolist() == manifest['image_ids'] and len(ids) == 1000
    rng = np.random.default_rng(20261130)
    indices = np.sort(np.concatenate([rng.choice(np.flatnonzero(routes == r), q, replace=False)
                                      for r, q in enumerate(quotas)]))
    assert len(np.unique(indices)) == 100
    cohort = dict(dataset=dataset, sampling_seed=20261130, indices=indices.tolist(),
                  image_ids=ids[indices].tolist(), route_counts=quotas)
    path = output/f'{dataset}_n100.json'
    if path.exists():
        assert json.loads(path.read_text())['image_ids'] == cohort['image_ids']
    else:
        path.write_text(json.dumps(cohort, indent=2)+'\n')
PY
```

The original companion `--limit 100` selects a prefix, **not** a stratified cohort. Create a separate patched preparation directory to use the selected indices without changing the original 1,000-image manifests.

```bash
cp -r "$KIT/server" "$KIT/server_stratified"
python - "$KIT/server_stratified/prepare.py" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
changes = {
    'n=a.limit; old={k:v[:n] for k,v in old.items()}': '''n=a.limit
    assert n==100
    cohort=json.loads((a.workspace/'jetson_cohorts'/f"{m['dataset']}_n100.json").read_text())
    indices=np.asarray(cohort['indices'],dtype=int)
    assert len(indices)==len(np.unique(indices))==n
    assert np.all((indices>=0)&(indices<1000))
    assert old['image_ids'][indices].tolist()==cohort['image_ids']
    old={k:v[indices] for k,v in old.items()}''',
    "saved['image_ids'][:n]": "saved['image_ids'][indices]",
    'item=ds[i];': 'item=ds[int(indices[i])];',
    'sc[i]': 'sc[indices[i]]',
    'sa[i:i+1]': 'sa[indices[i]:indices[i]+1]',
    'meta.update(n_images=n,': "meta.update(cohort_indices=indices.tolist(),sampling_seed=cohort['sampling_seed'],n_images=n,",
}
for old,new in changes.items():
    assert s.count(old)==1, old
    s=s.replace(old,new)
p.write_text(s)
PY
python -m py_compile "$KIT/server_stratified/prepare.py"
```

Run the patch only once on a fresh copy. Retain the cohort JSON files and patched code for reproducibility.

### 9.3. Generate matched replay packs

On the GPU server, activate the experiment environment and choose an available GPU (`cuda:0` below). First audit the six selected run families.

```bash
python "$KIT/server_stratified/prepare_suite.py" \
  --workspace "$WORK" --results "$RES" \
  --bdd-metadata "$BDD" --nu-metadata "$NU" --output "$PACKS" \
  --device cuda:0 --seeds 42 --primary-only --limit 100 --dry-run
```

Remove `--dry-run` to prepare all six packs. The script reuses the original target checkpoints and trained transfer surrogates. It regenerates adversarial pixels where necessary and computes new GPU-server reference predictions on exactly the exported pixels. Each pack contains `clean.npy`, `adv.npy`, `desktop.npz` and `pack.json`. Inputs are unnormalized FP32 tensors in [0,1], following the original resize and center-crop procedure. The script checks perturbation norms, labels and checkpoint identity.

Verify the image IDs and order across all three packs per dataset against the deployment cohort JSON. Retain the `archived_output_match` flag. Regenerated attacks can differ from historical outputs; the newly computed server predictions are the valid paired comparator. Do not compare the reduced deployment cohort directly with the full five-seed GPU results.

### 9.4. Export the exact CSA-GMoE checkpoints

Set `BDD_RUN` and `NU_RUN` to the model run directories containing `checkpoints/best.pt`, as identified by the dry-run commands above. Install `onnx` in the server environment if absent, and record its version. Export one model per dataset using the matching pack.

```bash
for dataset in bdd100k nuimages; do
  if [ "$dataset" = bdd100k ]; then
    META="$BDD"; RUN="$BDD_RUN"
  else
    META="$NU"; RUN="$NU_RUN"
  fi
  python "$KIT/server/export_matching.py" --workspace "$WORK" \
    --pack "$PACKS/${dataset}__csa__hsj__target-router__eps-0p03137255__seed-42" \
    --metadata-dir "$META" --run-dir "$RUN" --output "$MODELS/$dataset"
done
```

The exporter writes `model.onnx` and `identity.json` with checkpoint and graph hashes, class and expert order, and input-space information. The graph accepts batch-one pixel tensors and includes normalization internally. It exposes fused probabilities, routing weights and standalone expert probabilities. Do not substitute checkpoints from another CSA-GMoE experiment, or normalize the inputs twice.

### 9.5. Transfer and configure the Jetson

Copy the companion archive, six complete packs and both exported model directories to the Jetson, using SCP or another verified transfer method. For example, from the server with SSH access to the board:

```bash
# Replace with the actual SSH user and hostname.
JETSON=user@jetson-host
scp -r "$KIT" "$PACKS" "$MODELS" "$JETSON:~/"
```

On Jetson, use its native ARM64 CUDA-compatible environment. Do not copy the x86 server Conda environment. The recorded deployment used a Jetson-compatible ONNX Runtime GPU build `1.28.0+reachy.jp72.cu132.sm87`. Obtain a compatible ARM64 wheel for the installed Jetson Linux/CUDA/cuDNN stack; a generic CPU wheel is not a substitute. For a new environment, install the locally obtained wheel as follows.

```bash
python3 -m venv ~/csa_jetson_env
source ~/csa_jetson_env/bin/activate
python -m pip install numpy==1.26.4
# Set ORT_WHEEL to the actual compatible ARM64 wheel path before running.
python -m pip install "$ORT_WHEEL"
```

Skip environment creation if a verified working environment already exists. On the board, check the runtime and capture the environment before evaluation.

```bash
source ~/csa_jetson_env/bin/activate
cd ~/Jetson-Adversarial-Evaluation
sha256sum -c SHA256SUMS
python -c 'import onnxruntime as o; print(o.__version__, o.get_available_providers()); assert "CUDAExecutionProvider" in o.get_available_providers()'
python jetson/test_core.py
sudo nvpmodel -q
bash jetson/capture_environment.sh ~/adversarial_environment
tegrastats --interval 100
# Stop tegrastats with Ctrl-C after confirming VDD_IN telemetry.
```

Verify that the board is in its 15 W mode before measurement. Use stable cooling and no competing workload. Do not assume a power-mode identifier is portable across Jetson configurations.

### 9.6. Validate and run embedded inference

Perform a short smoke test in a separate directory before the final benchmark.

```bash
python jetson/evaluate.py \
  --pack ~/jetson_adversarial_packs_n100/bdd100k__csa__hsj__target-router__eps-0p03137255__seed-42 \
  --onnx ~/adversarial_models/bdd100k/model.onnx \
  --identity ~/adversarial_models/bdd100k/identity.json \
  --output ~/adversarial_smoke --benchmark both \
  --repeats 1 --idle 5 --warmup 5 --duration 10
```

The runner verifies graph and pack hashes, checks perturbation bounds and clean numerical parity (absolute tolerance 2e-5, relative tolerance 2e-4), and profiles provider placement. Inspect `metadata.json` for actual CUDA and CPU node placement. A CUDA provider listing alone does not establish GPU-only execution. Do not loosen tolerances after a failure.

Run the complete experiment in a fresh result directory.

```bash
python jetson/run_suite.py --packs ~/jetson_adversarial_packs_n100 \
  --models ~/adversarial_models --results ~/jetson_adversarial_results
```

The suite performs predictive evaluation on every image, then benchmarks clean inference once per dataset and each of the three adversarial conditions. This gives eight conditions and 24 benchmark repetitions. Timing cycles the first 32 prepared tensors. Host latency includes synchronous runtime dispatch and host-device transfers but excludes preprocessing, graph loading, attack generation and metric reduction. Throughput divides completed inferences by elapsed active time. Power integration uses the VDD_IN module input rail, not whole-board or wall-plug power. Preserve incomplete runs separately before retrying.

### 9.7. Reduce results and reproduce the deployment tables

Copy the device results and environment capture back to the analysis machine. Preserve the matching pack directories with `desktop.npz` and `pack.json`; the large image arrays are not needed for this reduction. With the companion package and NumPy available, run:

```bash
python "$KIT/jetson/compare.py" --packs "$PACKS" \
  --results /path/to/jetson_adversarial_results \
  --output desktop_vs_jetson_n100.csv
```

This produces paired platform statistics with 5,000 image-bootstrap replicates. The platform difference is Jetson minus GPU server. A zero macro-F1 difference indicates identical scores, not zero predictive performance. The bootstrap quantifies image variation conditional on seed 42; it does not estimate variability across attack seeds or independently trained models.

To consolidate the hardware measurements, save the following script as `summarize_hardware.py` or run it directly. It reads the per-pack `benchmark.csv` files, checks the expected conditions and reports means and sample SD across three repetitions.

```bash
python - /path/to/jetson_adversarial_results <<'PY'
import csv, json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
metrics = ['mean_host_latency_ms', 'p95_host_latency_ms', 'throughput_images_s',
           'idle_module_power_w', 'active_module_power_w',
           'module_energy_per_inference_j', 'incremental_module_energy_per_inference_j']
groups = {}
for path in root.glob('*/benchmark.csv'):
    assert (path.parent/'COMPLETED.json').is_file()
    m = json.loads((path.parent/'metadata.json').read_text())['pack']
    assert m['seed']==42 and m['n_images']==100 and abs(m['epsilon']-8/255)<1e-10
    with path.open() as f:
        for row in csv.DictReader(f):
            condition = 'clean' if row['condition']=='clean' else m['attack']
            groups.setdefault((m['dataset'], condition), []).append(row)
expected = {(d,c) for d in ('bdd100k','nuimages') for c in ('clean','hsj','square','transfer_pgd')}
assert set(groups)==expected
rows=[]
for (dataset,condition), records in sorted(groups.items()):
    assert sorted(int(r['repeat']) for r in records)==[1,2,3]
    result=dict(dataset=dataset,condition=condition,repetitions=3)
    for key in metrics:
        values=np.array([float(r[key]) for r in records])
        assert np.isfinite(values).all()
        result[key+'_mean']=values.mean()
        result[key+'_sd']=values.std(ddof=1)
    rows.append(result)
with open('hardware_summary_n100.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
PY
```

Use the two consolidated CSV files to produce three manuscript tables:

| Table | Metrics |
| --- | --- |
| Embedded robustness | Jetson route ASR, routing L1 shift and macro F1; 95% image-bootstrap intervals for ASR and macro F1 |
| Embedded hardware performance | Mean/p95 latency, throughput, idle/active module power, total/incremental module energy per inference; mean and sample SD |
| Appendix numerical agreement | Dominant-route agreement, thresholded prediction agreement, fused probability MAE, paired ASR and macro-F1 differences |

Route ASR and routing displacement have no attacked-versus-clean contrast for clean inputs; report a dash, not an artificial zero. Module energy per inference is integrated active energy divided by completed inferences. Incremental energy subtracts the estimated idle energy over the active interval. Inspect raw telemetry for gaps and thermal instability before accepting measurements.

### 9.8. Reference results and preservation

The recorded deployment results below are reference values, not acceptance thresholds for new runs.

| Dataset | Clean macro F1 | HSJ macro F1 | Square macro F1 | Transfer-PGD macro F1 |
| --- | ---: | ---: | ---: | ---: |
| BDD100K | 0.842 | 0.837 | 0.756 | 0.827 |
| nuImages | 0.777 | 0.776 | 0.513 | 0.701 |

Across the eight conditions, mean host latency ranges from 49.36 to 49.92 ms, throughput from 20.03 to 20.26 images/s, and module energy from 0.5288 to 0.5341 J/inference. Thresholded prediction agreement is 100% across platforms; HSJ dominant-route agreement is 93% on BDD100K and 92% on nuImages. These results establish inference feasibility under the evaluated conditions, not closed-loop driving safety or robustness to adaptive on-device attacks.

Preserve the cohort JSON files, exact checkpoint and graph identities, pack metadata, paired outputs, `COMPLETED.json`, provider profiles, raw power logs, benchmark CSVs, consolidated tables and environment captures. Keep datasets, attack pixels and weights outside Git unless redistribution is permitted. Publish the companion source package and aggregate CSVs alongside the repository release to support independent reproduction. Update the release checksum manifest after adding or modifying tracked source files.

## Protocol and interpretation

The primary pixel-space `Linf` budget is `8/255`. Sensitivity uses `2/255`, `4/255`, `8/255`, and `0.09`. Five attack or surrogate seeds are `42` through `46`. Target models use one training seed.

Direct attacks count every queried image, including clean references and initialization. Query results at 100, 250, 500, and 1,000 are prefixes of the same trajectory. HSJ may query points outside the perturbation ball during boundary search, but the returned adversarial example must still satisfy the bound. Transfer uses a shared 2,000-image acquisition bank and makes no target calls during subsequent PGD generation. The acquisition response contains both the route label and fused probabilities.

Bootstrap intervals resample paired image IDs while holding the five observed runs fixed. Between-run SD separately measures attack or surrogate variation. Neither quantity estimates target-model training variability. See `configs/protocol.json` for the recorded settings.

## Citation and license status

`CITATION.cff` provides software citation metadata. Add the article DOI when available. No software license has been assigned to this repository. Dataset and dependency licenses remain separate.
