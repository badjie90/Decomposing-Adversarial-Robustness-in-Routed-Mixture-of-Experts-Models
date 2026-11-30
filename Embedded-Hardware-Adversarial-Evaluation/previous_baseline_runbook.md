# Short Jetson evaluation for the CSA-GMoE paper and thesis

Prepared for **NVIDIA Jetson Orin Nano 8GB, Seeed Studio reComputer J3011, J401 carrier, 128GB NVMe**. JetPack is not yet known; identify the installed version below before choosing an ONNX Runtime package. This protocol uses the completed `results/v1` models and does not retrain anything.

## Ready-to-download evaluation kit

The prepared server archive is **`results/CSA_GMoE_Jetson_OrinNano_seed42_v1.tar.gz`**, with a sibling `.sha256` checksum file. Download both through your laptop, then copy them to the Jetson. The archive includes the four full ONNX graphs listed below, each graph's `manifest.json` and `parity_example.npz`, two exact 1,000-image input packs, the standalone runner, the suite script, this guide, and `SHA256SUMS` for the extracted files. It contains no training checkpoints or training images.

| Dataset | Model | Original server file, relative to Redesign |
|---|---|---|
| BDD100K | Conventional MoE, seed 42 | `results/v1/runs/bdd100k/conventional/seed42/onnx/model.onnx` |
| BDD100K | Revised CSA-GMoE, seed 42 | `results/v1/runs/bdd100k/revised/seed42/onnx/model.onnx` |
| nuImages | Conventional MoE, seed 42 | `results/v1/runs/nuimages/conventional/seed42/onnx/model.onnx` |
| nuImages | Revised CSA-GMoE, seed 42 | `results/v1/runs/nuimages/revised/seed42/onnx/model.onnx` |

Every `model.onnx` contains its trained backbone, gate, experts and feature-fusion head. These four full graphs are sufficient for the short evaluation. Keep each graph in its own dataset/model directory; the identical filenames do not indicate identical weights. The separate `gate.onnx`, `expert_0.onnx`, `expert_1.onnx`, `expert_2.onnx`, `backbone.onnx`, and `fusion.onnx` remain in their original server bundle for optional component studies. They are not needed in the quick-download archive.

On the Jetson, from the directory containing the downloaded archive:

```bash
sha256sum -c CSA_GMoE_Jetson_OrinNano_seed42_v1.tar.gz.sha256
tar -xzf CSA_GMoE_Jetson_OrinNano_seed42_v1.tar.gz -C ~
cd ~/csa_jetson
sha256sum -c SHA256SUMS
```

Extract into a fresh destination if `~/csa_jetson` already contains a different kit or results. Follow Section 4 to identify the installed runtime, then Section 6 to run. **Section 5 is only for rebuilding the kit**; the archived input packs are already prepared. Preserve the server's `results/jetson_transfer_v1/packs/` directories for the paired comparison in Section 7.

## 1. Recommended scope and time budget

Run **conventional MoE and revised CSA-GMoE**, on **BDD100K and nuImages**, using the already selected **seed-42 checkpoint** for each: four configurations total. Fix batch size at **1**, keep the current FP32 ONNX files, and use one power mode and one runtime configuration throughout. Seed 42 is specified in advance, not selected using test performance.

For the deadline, use **1,000 deterministically selected test images per dataset**. Both models use exactly the same images. The server will recompute the desktop comparison on these same IDs from the predictions already saved during the experiment. Retain the original full-test, five-seed tables as the main evidence about model quality. Call the new result a **paired deployment evaluation on a fixed test subset**, not a replacement full-test evaluation.

For latency and energy, use three repetitions, each with **30 seconds of model-loaded idle measurement, then 30 seconds of warmup, then at least 60 seconds of continuous measured inference**. The four configurations require **at least 24 minutes for these windows**, plus image inference, copying files, software setup, and any TensorRT engine building. These are planning figures, not a promise about an untested board. For 4,000 accuracy inferences, 50 ms/image adds about 3.3 minutes; 200 ms/image adds about 13.3 minutes. Check the first run before allocating the remaining time.

If a reviewer specifically requires complete test-set deployment accuracy, prepare with `--samples 0`: BDD100K has 10,000 test images and nuImages has 16,445. The preprocessed FP32 packs then occupy approximately 6.0 GB and 9.9 GB respectively, versus about 0.60 GB per 1,000-image pack. The runner memory-maps these files instead of loading the whole pack into the 8GB RAM.

## 2. Metrics to report

### Scientific comparison: same checkpoint and same inputs

| Priority | Metric | Meaning and comparison |
|---|---|---|
| Main | Macro F1 | Mean of the three class F1 scores at independent sigmoid threshold `>=0.5`. Report desktop, Jetson, and Jetson minus desktop. |
| Main | mAP | Mean **image-level multilabel average precision** over the three classes. This is not bounding-box/IoU detection mAP. |
| Main | Normalized routing entropy | Mean per-image gate entropy, divided by `log(E)`. Measures route concentration; compute identically on both platforms. |
| Validation | Probability and routing differences | Maximum/mean absolute difference from desktop outputs, and thresholded label agreement. Checks deployment fidelity even when rounded F1 is unchanged. |
| Useful supplementary | Routing competence gain and mean expert weights | Already available from the same forward pass. Useful to show that deployment preserves the MoE behavior; definition below. |
| Optional supplementary | Per-class F1 and macro ECE | Already calculated from saved outputs, without additional inference. ECE uses the existing 15-bin definition. |

For routing weights `r[i,e]`, calculate

```text
H_norm = mean_i( -sum_e r[i,e] * log(max(r[i,e], 1e-12)) / log(E) )
```

This is **not entropy of the average routing vector**. The current MoE has three experts; entropy is undefined for a one-expert control. For example, a hypothetical desktop value `0.987000` and Jetson value `0.986999` have a difference of `-0.000001`. Keep at least six decimal places for routing comparisons, and retain full precision in JSON/CSV.

The optional competence gain is the mean difference between uniform expected standalone expert BCE and gate-weighted expected standalone expert BCE. Positive values favor the gate under this diagnostic. It is not a measured improvement of the fused prediction over uniform feature fusion. High entropy is not automatically good or bad, and does not prove specialization. This is a **dense** MoE: all experts execute, regardless of gate entropy. Do not infer energy savings from routing balance.

The comparison helper calls the same scientific metric implementation as the original experiment. It matches IDs, labels, class order, checkpoint hash, model hash, and input-pack hash. Unsupported ranking metrics are left undefined; inspect the positive/negative counts rather than substituting zero. Do not alter the chosen subset to obtain a better result.

### Hardware measurements: one consistent execution scope

| Priority | Metric | Definition in the supplied runner |
|---|---|---|
| Main | Mean host inference latency, ms/image | Synchronous ONNX Runtime `session.run`, including its host/device copies and output availability. Excludes image decoding, preprocessing, model loading, and engine building. |
| Main | p95 host inference latency, ms/image | 95th percentile of the same measured calls; useful for responsiveness. Median is also saved. |
| Main | Throughput, images/s | Completed images divided by the actual active-window duration. Batch size is 1. |
| Main | Idle and active **module** power, W | Time-weighted `VDD_IN` power during the idle and active windows. Record the exact sensor and power mode. |
| Main | Module energy/inference, J/image | Integrated active-window module energy divided by completed images in that same window. |
| Supplementary | Incremental module energy/inference, J/image | The same energy after subtraction of the measured idle baseline. Report total energy first. |
| Optional diagnostic | Mean GPU compute time, ms | Obtain separately with native TensorRT `trtexec`; see Section 9. It is not the host latency above. |

Mean host latency, p95, throughput, and energy all come from the same three timed repetitions. Report the mean and sample SD across repetitions for run-level measurements; this is **measurement repeatability**, not the five-training-seed uncertainty in the main experiment.

Skip a new hyperparameter search, all 100 checkpoints, expert-removal tests, flip consistency tests, a batch-size sweep, and INT8 calibration for this short hardware study. The existing server study already covers the scientific ablations. Parameter counts do not need recomputing on the board. A GPU-utilization percentage is monitoring information, not a substitute for latency or energy. Jetson shares memory between CPU and GPU, so do not label total system RAM usage as dedicated GPU memory.

## 3. Module energy versus whole-device energy

On Orin Nano, NVIDIA documents `VDD_IN` as **total module power**. It does not establish the consumption of the complete J401 carrier, NVMe SSD, peripherals, and power supply. Label these measurements **module power** and **module energy/inference**, with `VDD_IN` in the table caption. Do not rename them “board energy” to match a desired column title, and do not add CPU/GPU sub-rails to `VDD_IN`: that would double count. [NVIDIA Orin power-monitor documentation](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html).

For actual whole-device/board power, use a logging DC input meter at the reComputer power input; an AC wall meter instead measures the system **including power-supply losses**. State which boundary was measured. The supplied automatic logger reads `tegrastats`; it does not control an external meter. Given the deadline, the built-in module measurements are a defensible minimum. Whole-device values can be left unreported if a suitable meter is unavailable.

For a timed active interval `[t0,t1]`, with `N` completed images:

```text
T                    = t1 - t0
E_active             = integral from t0 to t1 of P(t) dt
P_active             = E_active / T
throughput           = N / T
energy_per_image     = E_active / N
incremental_energy   = (E_active - P_idle*T) / N
```

The runner integrates timestamped samples with boundary interpolation and trapezoids. It uses the first/current `tegrastats` power reading, converts mW to W, and saves raw readings. These are sampled energy estimates, not measurements of individual kernel energy. Missing/gapped telemetry invalidates the affected power result. A negative incremental result is retained and flagged as an unreliable baseline comparison, not clipped to zero. NVIDIA describes the current/average fields and sampling interval in its [tegrastats documentation](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html).

Do not multiply power from one run by latency from another. Do not use the power-mode wattage limit, adapter rating, GPU TDP, or a hardware specification as measured active power.

## 4. On the Jetson: identify the software and current power state

Run these read-only commands on the Jetson and retain the output:

```bash
mkdir -p ~/csa_jetson/environment
cd ~/csa_jetson
{
  date -u
  tr '\0' '\n' </proc/device-tree/model
  uname -a
  cat /etc/nv_tegra_release
  dpkg-query -W nvidia-l4t-core nvidia-jetpack
  dpkg-query -W '*nvinfer*' 'cuda-cudart-*'
  python3 --version
} >environment/software.txt 2>&1
sudo nvpmodel -q --verbose >environment/power_mode.txt 2>&1
sudo jetson_clocks --show >environment/clocks.txt 2>&1
python3 - <<'PY'
import numpy, onnxruntime as ort
print('NumPy:', numpy.__version__)
print('ORT:', ort.__version__)
print('Providers:', ort.get_available_providers())
PY
```

If the `nvidia-jetpack` metapackage is absent, the L4T package/version is still useful; do not guess JetPack from the product name. Seeed supports different software images for this carrier family, so the installed release must be checked. [Seeed J401 carrier documentation](https://wiki.seeedstudio.com/J401_carrierboard_Hardware_Interfaces_Usage/).

The Jetson runner needs **Python, NumPy, and a JetPack-compatible ARM64 ONNX Runtime build with CUDA or TensorRT support**. It does not need PyTorch, torchvision, scikit-learn, the training dataset, or timm on the board. Use the existing working GPU environment if available. A generic `pip install onnxruntime` may provide CPU execution only; do not use that as a GPU result. Choose a GPU wheel/container that matches the installed Python, JetPack/CUDA/cuDNN/TensorRT versions. Do not reflash or upgrade a working Jetson merely to follow this guide. The official [CUDA provider compatibility documentation](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) and [TensorRT provider installation documentation](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) identify the required compatibility checks.

For the shortest baseline, use `CUDAExecutionProvider` if available. The runner requests disabled CUDA TF32 for the FP32 comparison; the `use_tf32` option requires ORT 1.18 or newer. Provider options and placement are recorded. If you use `TensorrtExecutionProvider`, describe that as a separate runtime condition; engine building occurs before timing, and FP32 input/output types alone do not guarantee that TF32 is disabled internally. Engines must be built for the target software/hardware configuration.

Keep the same supported power mode, fan/cooling setup, display state, and attached peripherals for all four runs. Record the current mode rather than assuming mode index 0 always means the same wattage. Do not run another GPU workload during benchmarking. Inspect the raw temperature/frequency logs for throttling. If it occurs, let the device cool and repeat under a consistent cooling configuration; a thermal limit is not a reason to remove an inconvenient result silently.

Verify that `tegrastats` is present and exposes `VDD_IN`:

```bash
tegrastats --interval 100
```

After several lines, press Ctrl+C. Expect a field such as `VDD_IN 5000mW/4800mW` (example values only). If unavailable or unreadable, resolve access to the board utility before the energy experiment; do not substitute another rail without checking its coverage. The runner terminates only its own logger process.

## 5. On the server: prepare exact inputs and copy the four models

This step uses the already tested server environment. The 1,000-image packs contain exactly the existing RGB resize, center crop, normalization, class order, labels, contexts, and IDs. This removes board-side preprocessing drift and avoids installing training dependencies there.

```bash
cd /mnt/nvme1n1/bbadjie/SEAS/AAutonomous/Baseline/Redesign
export PATH="/apps/conda/bbadjie/envs/bbadjie-base/bin:$PATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

mkdir -p results/jetson_transfer_v1/jetson
cp jetson/run_onnx.py jetson/run_suite.sh results/jetson_transfer_v1/jetson/
cp JETSON_RUNBOOK.md results/jetson_transfer_v1/

for dataset in bdd100k nuimages; do
  python -m redesigned.jetson_pack prepare \
    --manifest "results/v1/manifests/$dataset" \
    --output "results/jetson_transfer_v1/packs/$dataset" \
    --samples 1000 --selection-seed 2026
  for variant in conventional revised; do
    mkdir -p "results/jetson_transfer_v1/models/$dataset/$variant"
    cp -a "results/v1/runs/$dataset/$variant/seed42/onnx" \
      "results/jetson_transfer_v1/models/$dataset/$variant/seed42"
  done
done
```

Use a new transfer directory if rerunning preparation; the packs are immutable. Check the printed positive/negative class counts. The complete ONNX bundle includes the gate and each expert, but run `model.onnx` for the main comparison: it includes the backbone, all experts, gate, and correct learned feature fusion in one graph. Timing gate/experts separately and adding the values would not reproduce full-model latency.

From a machine that can reach the Jetson, replace the SSH account/address below:

```bash
rsync -avh --progress results/jetson_transfer_v1/ \
  JETSON_USER@JETSON_ADDRESS:~/csa_jetson/
```

If the server cannot reach the Jetson, transfer the same directory through your laptop or external storage. Retain all JSON/NPZ files. The runner checks content hashes. Neither raw training images nor training checkpoints are needed on the Jetson.

## 6. On the Jetson: run the short experiment in tmux

Use the Python environment whose GPU provider passed Section 4. Start a new terminal session:

```bash
cd ~/csa_jetson
tmux new -s csa_jetson
```

Inside tmux, activate that same environment if needed, then run:

```bash
cd ~/csa_jetson
bash jetson/run_suite.sh CUDAExecutionProvider
```

The script runs all four configurations serially, logs each command, and verifies completed output directories before skipping them on a subsequent invocation. It uses `VDD_IN`, batch 1, and three repetitions of idle 30 seconds → warmup 30 seconds → measured inference 60 seconds. A partial directory is preserved on failure; inspect the log, rename that partial directory, and rerun. Do not overwrite an existing completed result. A different provider requires a distinct output root, for example `bash jetson/run_suite.sh TensorrtExecutionProvider results/trt_fp32`; update the return/comparison paths accordingly. The default output root is `results/fp32`.

To detach, press **Ctrl+B**, release, then **D**. Reattach with:

```bash
tmux attach -t csa_jetson
```

tmux survives disconnecting your laptop; the Jetson must remain powered and awake. The runner's profiling pass records operator placement before timing. Inspect its provider summary: an available CUDA/TensorRT provider alone is not proof that every operation used it. CPU shape/control operations may be legitimate, but substantial CPU computation must be disclosed as mixed-provider execution.

For a single configuration, the equivalent command is:

```bash
python3 -u jetson/run_onnx.py \
  --bundle models/bdd100k/revised/seed42 \
  --pack packs/bdd100k \
  --output results/fp32/bdd100k/revised/seed42 \
  --provider CUDAExecutionProvider \
  --warmup-seconds 30 --idle-seconds 30 --duration 60 --repeats 3 \
  --power-rail VDD_IN --power-interval-ms 100
```

All three model outputs are retained: fused probabilities, routing weights, and standalone expert probabilities. The measured graph therefore includes these diagnostic outputs. Do not compare it with an engine stripped to fused output only and claim identical scope. Accuracy uses all 1,000 selected images; timing and energy cycle through the **first 32 preloaded images from that same pack**, identical across the two models. The latter is a repeated-input benchmark, not a timing average over all 1,000 images. Its throughput/energy describes continuous inference on ready tensors, **not a complete camera/JPEG-to-decision pipeline**. Per-repetition values are saved in `benchmark.csv`; `benchmark.json` also contains the mean and sample SD across repetitions.

## 7. Return predictions and generate the paired scientific tables

On the server, copy back the Jetson output tree. This is much smaller than copying the images back:

```bash
cd /mnt/nvme1n1/bbadjie/SEAS/AAutonomous/Baseline/Redesign
rsync -avh --progress JETSON_USER@JETSON_ADDRESS:~/csa_jetson/results/ \
  results/jetson_received_v1/
rsync -avh JETSON_USER@JETSON_ADDRESS:~/csa_jetson/environment/ \
  results/jetson_received_v1/environment/

export PATH="/apps/conda/bbadjie/envs/bbadjie-base/bin:$PATH"
for dataset in bdd100k nuimages; do
  for variant in conventional revised; do
    python -m redesigned.jetson_pack compare \
      --reference "results/v1/runs/$dataset/$variant/seed42/evaluation" \
      --hardware "results/jetson_received_v1/fp32/$dataset/$variant/seed42" \
      --pack "results/jetson_transfer_v1/packs/$dataset" \
      --output "results/jetson_comparison_v1/$dataset/$variant/seed42"
  done
done
```

Each comparison writes `comparison.csv` and `comparison.json`, including `normalized_routing_entropy`, desktop value, Jetson value, and their difference. The desktop values are recalculated on the selected image IDs from the archived predictions; there is no new desktop inference in this step. “Jetson metric” means a metric calculated from **Jetson-produced outputs**; calculating the reduction on the server does not change its meaning.

The JSON also contains per-output discrepancies, label agreement, coverage, identity checks, and the two sets of scientific metrics. A passed random-input export fixture is an initial check, not a substitute for these real-image comparisons. Small floating-point differences are expected, but investigate materially changed labels or metrics before reporting equivalence. Do not choose a tolerance after seeing the result to force a pass.

## 8. A fair desktop-versus-Jetson timing comparison

The existing `runs.csv` desktop latency uses PyTorch, device-resident input, five warmup passes and 20 measurements; it excludes transfer and preprocessing. The new host latency includes ONNX Runtime's transfer/output costs. Therefore **do not compute a hardware speedup by directly dividing those two columns**.

If a cross-device speed comparison is needed, rerun the new runner on an otherwise idle server GPU with the same ONNX file, input pack, batch size, provider, precision and timed-loop scope. Use the same ORT version where compatible; otherwise report the software difference as part of the platform comparison. This takes minutes and does not train a model. Check GPU occupancy before choosing a device.

Example on the server for one model, choosing physical GPU 0 only if available:

```bash
nvidia-smi
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
python jetson/run_onnx.py \
  --bundle results/v1/runs/bdd100k/revised/seed42/onnx \
  --pack results/jetson_transfer_v1/packs/bdd100k \
  --output results/desktop_onnx_timing_v1/bdd100k/revised/seed42 \
  --provider CUDAExecutionProvider \
  --warmup-seconds 30 --idle-seconds 0 --duration 60 --repeats 3
```

Repeat for the other three configurations if including that timing table. The server also needs a working GPU-enabled ONNX Runtime installation; an existing PyTorch CUDA environment alone does not establish this. Without a comparable idle server measurement, report Jetson timing independently and use the existing desktop outputs only for scientific parity. The server example intentionally has no `--power-rail`: it produces no fabricated desktop energy comparison.

## 9. Optional native TensorRT GPU compute time

This is optional because host latency, throughput and module energy already answer the practical deployment question. `trtexec` reports GPU compute time separately from host/transfer measures and may pipeline inferences, so its throughput is not generally `1000 / mean latency`. Its engine and execution schedule are different from the Python ONNX Runtime runner. Put these values in a separately labeled **native TensorRT** row; do not combine that throughput with the runner's energy interval. [NVIDIA benchmarking definitions](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html).

On JetPack installations, locate the installed executable with `command -v trtexec` or check `/usr/src/tensorrt/bin/trtexec`. Save `trtexec --help` and its version information. The following example targets TensorRT **8.x/10.x**; check that its flags exist in the installed version:

```bash
mkdir -p engines native_trt
TRTEXEC=/usr/src/tensorrt/bin/trtexec
"$TRTEXEC" --help >native_trt/trtexec_help.txt 2>&1
"$TRTEXEC" \
  --onnx=models/bdd100k/revised/seed42/model.onnx \
  --saveEngine=engines/bdd100k_revised_seed42_fp32.engine \
  --minShapes=image:1x3x224x224 \
  --optShapes=image:1x3x224x224 \
  --maxShapes=image:1x3x224x224 \
  --noTF32 --skipInference >native_trt/build.log 2>&1

python3 - <<'PY'
import numpy as np
x = np.load('packs/bdd100k/images.npy', mmap_mode='r')
np.ascontiguousarray(x[0:1], dtype=np.float32).tofile('native_trt/input.bin')
PY

for repetition in 1 2 3; do
  "$TRTEXEC" \
    --loadEngine=engines/bdd100k_revised_seed42_fp32.engine \
    --shapes=image:1x3x224x224 \
    --loadInputs=image:native_trt/input.bin \
    --warmUp=10000 --duration=60 --iterations=1 \
    --exportTimes="native_trt/times_$repetition.json" \
    >"native_trt/run_$repetition.log" 2>&1
done
```

Read `GPU Compute Time: ... mean = ... ms` from each log, and summarize the three means. Save host latency and throughput only with this native-runtime label. This optional microbenchmark repeats one real prepared input; it is not the accuracy pass. Build time and warmup are excluded from the reported steady-state timing. Use unique engine/output names for each checkpoint.

Transfer and CUDA-graph defaults differ across TensorRT versions. In particular, TensorRT 11 changes defaults and has `--includeDataTransfers`; do not apply a legacy command to it without adapting to its own help. Explicitly record whether transfers and CUDA graphs are included. `--useSpinWait` can change CPU power, so do not introduce it in just one condition. See [NVIDIA's trtexec examples](https://github.com/NVIDIA/TensorRT/blob/main/samples/trtexec/README.md) and the [TensorRT 10.x command reference](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/reference/command-line-programs.html).

FP16 can be a later, separately labeled condition after validating real-image outputs again. It is not required for the short FP32 deployment comparison. Do not report an FP32-versus-FP16 speed difference as solely a hardware difference.

## 10. Suggested paper/thesis presentation

**Table A — deployment fidelity:** dataset, model, seed, image count, runtime/precision, desktop macro F1, Jetson macro F1, mAP on each, normalized entropy on each, and deltas. Keep the original five-seed full-test table elsewhere. Probability discrepancies and label agreement can go in a validation paragraph or appendix.

**Table B — Jetson inference cost:** dataset, model, runtime, precision, batch, power mode, mean/p95 host latency, throughput, idle/active **module** power, total module J/image, and optionally incremental module J/image. State `VDD_IN`, 100-ms requested sampling, three repetitions, and excluded preprocessing/build costs. Preserve per-repetition values alongside the summary. If an external meter is added, give whole-device energy a separate, correctly scoped column.

For a short thesis figure, plot **energy/image versus host latency**, one point per model/dataset with variation across the three repetitions. A separate paired entropy/F1 table is clearer than treating small numerical drift as a new model improvement. Avoid claiming statistical equivalence from one seed or claiming generalization from this small deployment subset.

Suggested methods wording, to complete only after measurements:

> We evaluated the conventional MoE and revised CSA-GMoE seed-42 checkpoints on a fixed, reproducibly selected subset of 1,000 test images per dataset. Identical preprocessed FP32 tensors and frozen model parameters were used for the desktop/Jetson comparison. Batch-1 inference ran on an NVIDIA Jetson Orin Nano 8GB in a Seeed reComputer J3011 with the recorded software and power configuration. Runtime and module energy were measured over three repeated steady inference intervals. Energy was estimated by integrating timestamped VDD_IN samples over the counted inference window. These sensor readings describe module power, not total carrier-board/SSD or wall-plug consumption. The full-test five-seed server evaluation remains the primary model-quality analysis.

## 11. Validation status of the supplied helpers

The pack/comparison helper and standalone runner have local unit and CPU integration checks. The short CPU checks are software validation only and are kept under `results/verification/jetson_protocol_20261125/`. They are not Jetson performance results. Actual Jetson provider compatibility, telemetry access, numerical parity, temperatures, timing, and energy must be established on your device before filling the hardware tables.
