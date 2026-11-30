# Embedded adversarial evaluation of CSA-GMoE

This package supports a short, paired GPU-server versus NVIDIA Jetson Orin Nano 8 GB deployment study for *What Drives Adversarial Robustness Degradation in Driving Mixture-of-Experts Models?* It is an inference study on fixed digital adversarial examples, not a new adaptive attack on the deployed target, a defense evaluation, or a closed-loop driving experiment. No model training or surrogate training is required on Jetson.

## 1. Experimental scope and priority

Use the manuscript's original fixed 1,000-image cohort per dataset and the exact CSA checkpoint for each dataset. Do not substitute the conventional/revised CSA models from the separate baseline experiment. The adversarial paper uses the original condition-supervised architecture (corrected disjoint-validation BDD100K checkpoint and existing nuImages checkpoint). Its structural control is a custom sparse token MoE, not the conventional dense MoE from the baseline study.

| Setting | Value |
|---|---|
| Datasets | BDD100K, nuImages |
| Target | CSA-GMoE; router-targeted primary analysis |
| Attack | HSJ, Square, transfer-PGD |
| Pixel L-infinity epsilon | 2/255, 4/255, 8/255, 0.09 (stress test) |
| Direct attack budget | 1000 image queries, including clean reference |
| Transfer attack | Original target-specific 2000-response surrogate, 100 iterations, 3 restarts, epsilon/4 step |
| Seeds | 42 first; optionally 43–46 |
| Preprocessing | Original resize 255 / center crop 224; perturb before ImageNet normalization |
| Jetson | FP32, batch one, CUDA EP, TF32 disabled, 15 W, stable cooling |

**Priority A:** seed 42, all three attacks at 8/255 on both datasets. Benchmark clean and the three attack conditions separately (eight timed conditions). Three repetitions of 10 s idle, 10 s warmup, 20 s active each; total nominal timed windows 16 minutes, excluding model loading, inference passes, preparation and telemetry checks. The previous baseline used 30/30/60 s windows; do not describe these shortened windows as the same protocol. If strict cross-experiment timing comparability is necessary, use `evaluate.py --idle 30 --warmup 30 --duration 60` for all compared runs.

**Priority B:** remaining three epsilon values, seed 42, predictive fidelity only (default suite benchmarks only 8/255). Add `--benchmark-all-budgets` to measure separate energy/latency for all budgets; this is optional, not necessary for the reviewer response. A dense fixed-computation graph need not become more expensive solely because perturbations are larger. Do not assume unchanged cost; measure the selected conditions.

**Priority C:** additional seeds 43–46, especially at 8/255, if the manuscript's five-run comparison is required. Fused-target and sparse model are optional extensions, not included in automated suite. They require matching exports, and sparse capture-mode ONNX is not a valid measure of actual sparse dispatch cost. Controlled CA/AC recombination is not supported by a full inference graph; do not infer routing recovery from independent expert probabilities. The manuscript retains its desktop intervention evidence.

If attack regeneration itself is too costly, predeclare `--limit 200` for every job and use exactly that same first 200 IDs from the original manifest, without choosing by attack success. Label results a reduced-cohort deployment study, never the full manuscript cohort. Class support may be limited, especially BDD100K car negatives. Prefer full 1000 when feasible. Do not compare a seed-42 or reduced-cohort result directly to a five-seed full-cohort mean as though matched.

## 2. Why replay instead of attack generation on Jetson?

The supplied `revision/run.py` computes `result.x_adv` in memory, saves model outputs and norms, and does not persist final adversarial pixels. Existing `raw_runs/*.npz` is not an image pack. Neither saved features nor norms can reconstruct a perturbation. The baseline Jetson input packs may have different IDs, preprocessing or checkpoints. Use the adversarial study's own manifests and labels.

If exact final FP32 pixels were saved separately, use them; otherwise regenerate them on the original GPU server using the same source, checkpoint, attack settings, original surrogate and stable image seeds. The script recalculates desktop predictions for the very same pixels it exports, and checks them against archived outputs and norms. Regeneration can differ because of GPU/algorithm numerical sensitivity (especially HSJ). `archived_output_match` documents this check, not proof of byte-identical archived pixels. If false, use regenerated desktop predictions as the paired comparator and label it a new matched replay study; do not claim to reproduce the archived manuscript's exact attack outcomes. Regeneration of direct attacks can itself be costly; start with Priority A or a predeclared smaller cohort. No new attack generation on Jetson.

## 3. Package and prerequisites

```
Jetson-Adversarial-Evaluation/
  README.md
  server/prepare.py             # individual desktop replay pack
  server/prepare_suite.py       # discover exact archived run families
  server/export_matching.py     # optional export outside this folder
  jetson/evaluate.py            # paired inference and timing/power
  jetson/run_suite.py           # automated Jetson evaluation
  jetson/compare.py             # local or server bootstrap reduction
  jetson/metrics.py             # unchanged original metric implementation
  jetson/capture_environment.sh
  jetson/gpu_compute_optional.sh
  jetson/test_core.py
  previous_baseline_runbook.md  # background, not this experiment's protocol
  SHA256SUMS
```

No ONNX weights, datasets, adversarial image arrays, original raw run files or surrogate weights are included. Keep existing baseline assets intact. Server scripts import the original `revision` package in its existing workspace because it also depends on baseline training source and dataset metadata. Do not install the server's x86 conda environment on Jetson. The supplied scripts have been syntax checked and synthetic metrics/telemetry tested; real model export, GPU regeneration and Jetson execution are untested here. Never run Python with `-O` (assertions enforce validation).

## 4. GPU server: prepare the input packs

Activate the original revision experiment environment. Define paths (adjust `WORK` to your actual revision directory, not the separate baseline redesign project):

```bash
WORK=/mnt/nvme1n1/bbadjie/SEAS/AAutonomous/Revision-Adv-Evaluation-ESWA/revised_experiments
KIT=/path/to/Jetson-Adversarial-Evaluation
RES="$WORK/results"
BDD=/mnt/nvme1n1/bbadjie/SEAS/AAutonomous/Baseline/BDD100k/data/metadata_files/metadata-New
NU=/mnt/nvme1n1/bbadjie/SEAS/AAutonomous/Baseline/Nuimages/metaoutputs/nuimages_metadata
PACKS="$WORK/jetson_adversarial_packs"
cd "$WORK"
```

Check GPU occupancy and use the assigned idle GPU. Dry-run validates archived run families, checkpoint paths, fixed manifest hashes and saved surrogate locations. If data or surrogate paths have moved, repair the explicit paths rather than selecting unrelated files.

```bash
python "$KIT/server/prepare_suite.py" --workspace "$WORK" --results "$RES" \
  --bdd-metadata "$BDD" --nu-metadata "$NU" --output "$PACKS" \
  --device cuda:0 --seeds 42 --primary-only --dry-run
```

Remove `--dry-run` to generate the six primary packs. If deadline requires a 200-image fixed prefix, append `--limit 200` consistently from the first run. To prepare all budgets later, remove `--primary-only` and retain the same cohort/seed settings. To produce five-run results add `--seeds 42 43 44 45 46`. Completed packs are hash-checked and skipped; partial directories must be preserved/renamed before retrying. A full FP32 1000-image clean + adversarial pack uses about 1.2 GB; 24 packs (one seed, all budgets) use about 29 GB decimal. Five seeds should be staged in batches, not all copied at once. For deadline planning, direct attacks can require up to 1000 target queries per image; time a first server job and scale from measured throughput, not Jetson inference speed. No new training is scheduled.

For one explicit archived run, or if saved pixels exist:

```bash
python "$KIT/server/prepare.py" --workspace "$WORK" \
  --raw /path/to/original/raw_run.npz --manifest /path/to/original_manifest.json \
  --metadata-dir "$BDD" --run-dir /path/to/csa_checkpoint_run \
  --output "$PACKS/my_run" --device cuda:0
```

For transfer-PGD add `--surrogate /path/to/original_surrogate.pt`. Alternatively add `--saved-pixels /path/to/pixels.npz` (arrays `image_ids`, `pixels_clean`, `pixels_adv`, unnormalized float32 in [0,1], manifest order). This bypasses attack generation. The supplied server code uses original attack hyperparameters from each archived JSON; no changes to optimization, labels, or query limits. Do not use saved pixels from another target or seed. Pack files: `clean.npy`, `adv.npy`, `desktop.npz`, `pack.json` (provenance and SHA-256). Keep all four for Jetson. Keep the small latter two locally for comparison after transfer.

## 5. Mandatory checkpoint and graph check

Your previous `~/csa_jetson/models/.../revised/seed42/model.onnx` may not correspond to the manuscript's CSA checkpoint. Compare checkpoint SHA-256 in its original export manifest to `checkpoint_sha256` in the new `pack.json`. Check class order, expert order and input normalization contract too. A matching filename, architecture, or seed is NOT sufficient. The old conventional model is not the sparse model used in the manuscript. Do not create an identity file by copying the expected hash from the pack unless the actual ONNX export provenance verifies it.

The Jetson suite expects a model directory OUTSIDE this kit:

```
~/adversarial_models/bdd100k/model.onnx
~/adversarial_models/bdd100k/identity.json
~/adversarial_models/nuimages/model.onnx
~/adversarial_models/nuimages/identity.json
```

Use symbolic links to already present graphs if verified. For each identity.json use the actual verified export fields: `dataset`, `model` (`csa`), `checkpoint_sha256`, `onnx_sha256`, `class_names` (ordered), `expert_names` (ordered), `input_space` (`pixels` if normalization internal, `imagenet_normalized` if the input graph expects already normalized pixels). The graph must expose `probabilities`, `routing`, `expert_probabilities`. `sha256sum model.onnx` supplies the actual ONNX hash, not the checkpoint hash. If export provenance is missing or incompatible, stop and export the correct checkpoint separately on the server, rather than silently using a different model:

```bash
python "$KIT/server/export_matching.py" --workspace "$WORK" \
  --pack /path/to/one_bdd_pack --metadata-dir "$BDD" \
  --run-dir /path/to/the/exact/bdd_csa_run \
  --output /path/to/adversarial_models/bdd100k
```

Repeat for nuImages. This exporter includes ImageNet normalization inside a batch-one ONNX graph and creates identity.json automatically. It does not retrain. Export is conditional and has not been validated on your specific models; the board runner verifies actual real-image clean outputs (atol 2e-5, rtol 2e-4) before benchmarking. If parity fails, investigate graph/normalization/checkpoint/precision rather than loosening tolerance post hoc. Adversarial output errors and decision agreement are separately reported, not forced to match. Transfer matching model files only if they are actually needed, separately from this kit.

## 6. Jetson: stage and check

Transfer the code archive and selected packs through your local machine. Place them at `~/Jetson-Adversarial-Evaluation` and `~/jetson_adversarial_packs`. Preserve the existing working software stack (Python 3.12, NumPy 1.26.4, ONNX Runtime GPU 1.28.0+reachy.jp72.cu132.sm87 from the earlier experiment). No PyTorch needed on Jetson. Use existing virtual environment and installed CUDA/cuDNN.

```bash
source ~/csa_jetson_env/bin/activate
cd ~/Jetson-Adversarial-Evaluation
sha256sum -c SHA256SUMS
python -c 'import onnxruntime as o; print(o.__version__,o.get_available_providers())'
python jetson/test_core.py
bash jetson/capture_environment.sh ~/adversarial_environment
sudo nvpmodel -q
tegrastats --interval 100
# Stop tegrastats with Ctrl+C after checking VDD_IN.
```

Use the previously verified 15 W mode, stable ambient/cooling conditions and no competing compute. Don't change installed packages or power mode unnecessarily. The earlier DRM warnings alone do not establish CPU fallback. The runner records actual provider placement from a separate profiled clean inference and disables runtime fallback; inspect CPU nodes, if any, before claiming GPU-only execution. It also checks effective TF32 setting. Power parser handles two- and three-value tegrastats formats and takes the current first field.

## 7. Jetson: evaluate

```bash
python jetson/run_suite.py --packs ~/jetson_adversarial_packs \
  --models ~/adversarial_models --results ~/jetson_adversarial_results
```

The default runs scientific inference for each supplied pack; clean energy measured once per dataset, and each primary attack energy measured at seed 42. For no timing use `--no-benchmark`; for all budgets use `--benchmark-all-budgets`. Don't mix timing plans in an existing result directory. If interrupted, preserve/rename partial output; completed metadata is checked before skipping. Run on a clean result directory for final reporting. The suite handles CSA router packs only. `evaluate.py` can also evaluate a separately verified fused-target pack, or a graph of another architecture with the required outputs, but do not misrepresent sparse dispatch.

To test one pack before the suite (separate output):

```bash
python jetson/evaluate.py --pack /path/to/pack \
  --onnx ~/adversarial_models/bdd100k/model.onnx \
  --identity ~/adversarial_models/bdd100k/identity.json \
  --output ~/adversarial_smoke --benchmark both --repeats 1 --idle 5 --warmup 5 --duration 10
```

This is a short timing validation, not a final benchmark. The scientific pass still uses every image in the chosen pack. Final repeated timing cycles the first 32 prepared tensors, excludes preprocessing, attack generation, model loading, profiling and metric reductions; synchronous host latency includes ORT dispatch and input/output transfers. GPU placement profiling is separate from timing. Timing and throughput represent continuous inference on prepared digital inputs, not camera-to-actuator latency. Check raw power logs for thermal/clocks and telemetry gaps. A gap >0.5 s or insufficient samples invalidates the measurement. Report the three repeats as mean ± sample SD. Negative incremental energy is possible if measured active power is below idle; preserve and investigate, do not clip.

## 8. Metrics to report

### Scientific comparison (same inputs and checkpoint)

- Route ASR: mean indicator argmax(alpha_adv) differs from argmax(alpha_clean); equivalent to the manuscript's top-1 flip rate. Each platform uses its own paired clean route.
- Routing L1 shift: mean per-image sum of absolute routing weight differences (not mean across experts).
- Clean and adversarial macro F1 at 0.5; full F1 degradation = clean minus adversarial F1. Macro F1 uses the original complete fixed class set.
- mAP and macro AUROC: computed with the original implementation; include if space allows, otherwise appendix. Undefined class statistics remain undefined, never zero or silently excluded.
- Clean/attacked platform route agreement, thresholded-label agreement and probability MAE (numerical deployment fidelity, appendix).

No duplicate top-1 flip metric, no entropy/collapse sweep, no surrogate scaling, no expert-level diagnostics for this short experiment. Query counts and L-infinity norms are integrity checks; they are not a new Jetson attack-cost measurement. The original controlled routing attribution contrasts remain in the manuscript; this full ONNX graph cannot evaluate CA/AC. If an on-device intervention study is demanded, export feature and fusion endpoints from exact checkpoints and verify CC/AA equivalence first.

### Embedded metrics

| Metric | Definition |
|---|---|
| Mean host latency (ms) | Mean wall-clock synchronous ORT call per image |
| p95 host latency (ms) | 95th percentile of same calls |
| Throughput (images/s) | Completed inferences / actual active window seconds |
| Idle module power (W) | Integrated VDD_IN idle energy / idle duration |
| Active module power (W) | Integrated VDD_IN active energy / active duration |
| Module energy per inference (J) | Active integrated VDD_IN energy / completed inferences |
| Incremental module energy per inference (J) | (Active energy − idle mean power × active duration) / completed inferences |

VDD_IN is module-input rail power, not full carrier-board/SSD/wall-plug power. To claim whole-board energy, measure DC input with a suitable external logging meter; otherwise use the word **module**. Timestamps are host receipt times; integration uses interpolated measurement boundaries and trapezoidal integration. Raw and parsed power logs are retained. No estimation from TDP or GPU utilization.

Mean GPU compute time is optional: ONNX Runtime host latency does not isolate GPU kernels. If required, use a separate native TensorRT microbenchmark with the correct graph input name and static batch-one export, after verifying trtexec support and numerical fidelity of that runtime. Example:

```bash
bash jetson/gpu_compute_optional.sh ~/adversarial_models/bdd100k/model.onnx \
  ~/adversarial_models/bdd100k/identity.json /path/to/primary_pack \
  ~/trt_gpu_timing_bdd_square adv
```

The script builds an FP32/no-TF32 engine and repeats the first real tensor for three 10-second measurements (not the ORT 32-image cycle). Check TensorRT version/help, actual precision and output parity independently; dynamic shape graphs may require `--minShapes=image:1x3x224x224 --optShapes=image:1x3x224x224 --maxShapes=image:1x3x224x224` at build time. Use identical settings for clean and attack inputs and reuse the same verified engine where possible. Save `GPU Compute Time` means from the three logs, report separately as native TensorRT GPU compute time. Do not mix with ORT host latency/energy or infer GPU time by subtraction. If TRT parity/timing is unavailable, omit this optional metric rather than fabricate it. This helper has not been tested on the board.

## 9. Local machine: compare and report

Copy `~/jetson_adversarial_results` and `~/adversarial_environment` to your local machine. Retain a copy of each small `desktop.npz` and `pack.json` in the original pack directory names; the large image arrays are not required for metric reduction. Run using NumPy (no GPU needed):

```bash
python jetson/compare.py --packs /path/to/compact_packs \
  --results /path/to/jetson_adversarial_results --output comparison.csv
```

Use `--pair PACK RESULT` repeatedly if comparing only selected runs. `--bootstrap 5000` is default with seed 20261029, as in the manuscript. The same image multiplicities are reused for both platforms and all matching attack seeds. Report the mean, conditional percentile 95% CI, sample SD across seeds (undefined for one seed), and paired Jetson-minus-desktop difference with CI. Never interpret these as uncertainty across independent target-model trainings. Keep matched regenerated reference outputs separate from original archived outputs if regeneration differs. The default seed-42 study cannot be directly equated to Table 1's five-run mean; compare against seed-42 desktop outputs, or complete all five matched runs. Verify `all_archived_outputs_match` before making any statement about agreement with historical results. To compare hardware speed across platforms, rerun the same ONNX host timing protocol on desktop; do not divide incompatible original PyTorch timing by ORT timing. Power/energy desktop comparisons require an independently matched measurement boundary.

**Suggested paper table:** dataset, attack, epsilon, desktop/Jetson Route ASR, desktop/Jetson routing L1 shift, desktop/Jetson macro F1; paired difference CI in supplement. At 8/255 original Table 1 gives BDD100K HSJ ASR 0.340 [0.314,0.367], Square 1.000, transfer 0.190; nuImages HSJ 0.236, Square 0.994, transfer 0.164. These are five-run historical references, not fabricated Jetson values or seed-42 references. Use original paper's Table 1 as background only until fully matched. Include a second compact table with clean and each attack at 8/255: mean/p95 host latency, throughput, active module power, energy/inference. Idle and incremental energy can be in appendix. The thesis can include the additional budgets and confidence intervals. Avoid claims of real-time vehicle safety from image-level inference alone.

## 10. Return and preserve artifacts

Keep `jetson.npz`, `metadata.json`, `COMPLETED.json`, profiles, benchmark JSON/CSV, power logs, environment captures, pack metadata and desktop references. Keep attack pixels privately under dataset terms; do not publish them automatically. Publish scripts and de-identified measurement records only after reviewing paths, IDs, licensing and institutional requirements. No actual Jetson adversarial results are provided by this package. Inspect results before drafting manuscript claims.
