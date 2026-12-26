# Particle sliders for Qwen3.5

**Historical rank-8 memory estimate:** BF16 particle training: **12 GiB GPU / 12 GiB host** at batch 4/384 tokens; bounded 2048-total sampling: **8 GiB GPU**. Current training uses raw weights. [Full memory ledger and limits](MEMORY.md). These are planning estimates, not measured peaks.

This project trains a **particle slider**: a learned adjustment to Qwen3.5-0.8B
whose strength can be turned up or down. The aim is to improve the model's
answers to math questions while keeping the original model weights fixed.

**The goal is a particle slider that beats the original model. We have not
achieved that yet. Nothing has been submitted to Delta League, and the research
PR is closed.** The last training run has finished; no training job is currently
running from this project session.

Fresh `train-particle` and `search` runs use **particle-joint2-r16-v1**, the current leaderboard winner, with stock unified_v20 on ParticleGAN 0.18.1 and core 0.18.1. Shared-net branches (rank 16, alpha 8) each route into one shared 256×4 cloud and one shared width-384 mixing net. They attach to Q/K/V/O in full attention and the packed QKV and output projections in linear attention. The joint2 critic reads each input's native final-token [candidate, target, neutral] triplet in one spectrally normalized width-128 encoder and scores `0.5 * (J(c, t, n) - J(t, c, n))`, with sigma 0.15 and response scale 1. The final-token response supplies one position per input.

The two-update, RAW/FULL replay and rank-16 student export check on a CPU random-weight Transformers Qwen3.5 model predates the joint2 port and used the anima-2b-v2 (cycle28) profile. The math results below belong to earlier experiments. Pretrained math gains and memory for this profile remain unmeasured.

Archived `anima-2b-v2` (cycle28) RAW exports from the reviewed ParticleGAN 0.16.2 runtime and from the pre-joint2 ParticleGAN 0.17.0 runtime also replay in the current environment. FULL checkpoints bind the product's source hashes, so resume a pre-joint2 cycle28 FULL with [its original product revision](https://github.com/HyperGAN/qwen35-particle-sliders/tree/b73ec11). Resume a 0.16.2 FULL checkpoint with [its original product revision](https://github.com/HyperGAN/qwen35-particle-sliders/tree/76797bd).

For the previous recipe, set `"profile": "qwen35-routed-v1"` in its original core/ParticleGAN 0.16.0 environment. Unversioned FULL and RAW select that historical path. To recreate its environment, install [the previous product revision](https://github.com/HyperGAN/qwen35-particle-sliders/tree/19f170a7ca788cf2885b31f8425a86c8477ee3fa) in a separate environment.

See the [current goal and metric guide](docs/goal-and-metrics.md) for the remaining
work, which numbers are lower-is-better, and how to compare a promising slider
ON versus OFF on answer quality.

## What is a slider?

A slider adds small trainable modules, called **adapters**, inside an existing
model. Here, the adapters adjust calculations in the model's text layers.
We train those additions while leaving the original model weights unchanged.

The slider's strength controls how much of the learned adjustment is applied:

| Strength | What it does |
| --- | --- |
| `0` | Uses the original model without the adjustment. |
| `0.5` | Applies half of the learned adjustment. |
| `1` | Applies the full learned adjustment. |

The number controls the size of the adjustment. It does not measure reasoning
ability, and turning it up does not guarantee better answers. The recorded
training used strength `1`; it did not establish useful behavior at every setting.
This repository provides Python code and command-line tools, not a visual slider UI.

## What makes this a particle slider?

The fresh adapters share a bank of 256 learned four-dimensional vectors called **particles**. The historical rank-8 adapters shared 128. Each
adapter uses the model's intermediate values to choose how to mix information
from that bank. This lets its adjustment depend on the input, rather than
always applying the same linear transformation.

The shared [particle-sliders](https://github.com/HyperGAN/particle-sliders) engine
uses ParticleGAN's training recipe. The routed adapter architecture was adapted
from [the Glimmer particle-slider project](https://github.com/mikkel/meta-glimmer-particle-slider).
A GAN is a training setup in which one network learns an adjustment and another,
called a **critic**, learns to detect the remaining error.

For this experiment:

1. Take a math question and its worked solution from the GSM8K training dataset.
2. Run the original model with the worked solution supplied as extra context.
   Save its internal representation (the numbers it computes inside the model)
   as the training target.
3. Run the model with the particle slider using the question without that extra
   solution context. Both runs also receive the same short solution prefix,
   which can be empty.
4. Train the particle slider to reduce the difference between those internal
   representations, using the ParticleGAN critic.

The hypothesis is that learning this adjustment will help the model answer
questions when the worked solution is absent. **Matching internal representations
better does not itself prove that answers improve.** In the completed experiment,
that matching improved, but the answer-quality checks did not show a win.
The particle training uses worked solutions as guidance; it does not directly
train next-token answer prediction.

## Why is there also a supervised LoRA experiment?

We ran a separate comparison using **LoRA** (low-rank adaptation), a simpler
adapter made from two small matrices. “Supervised” means that we supply a question and its known
worked answer, then train the adapter to predict the answer's next tokens.
The training error is computed on the worked answer, not the question.

That comparison uses the same source data and model layers, but it has no
particle bank or GAN critic. It is a separate experiment, not a stage in particle
training. The half-strength and full-strength LoRA results come from the same
trained adapter with different strength settings.

**The project remains focused on particle sliders. The supervised comparison
is not a replacement for that goal or a fallback submission.** Its historical
results are retained in the [experiment record](https://github.com/HyperGAN/qwen35-particle-sliders/blob/97f5d7e9d648c4f4408a0a4770e630b1a2bffe2e/evidence/final-experiment.json).

## What did we train, and did it work?

In the earlier v0.1.0 experiment, we tried four particle-training settings for 32 updates each, then trained a
fresh particle slider for 256 updates using the selected setting. The settings
were selected by internal-representation matching, not by demonstrated answer
quality. The data came from a small GSM8K training subset: 125 retained training
questions, 32 separate development questions, and 31 separate calibration
questions used for export.

For Delta League's weight-patch format, we also fitted a simpler linear adapter
to approximate the particle slider. This conversion is called **distillation**:
the original particle slider is the *teacher*, and the approximation is the
*student*. The student can be merged into model weights; the input-dependent
particle teacher cannot be merged exactly. The scores below are for the student,
so they do not establish the teacher's full performance.

| Model | Average accuracy across nine local benchmark tasks | Correct math answers in a small local check |
| --- | ---: | ---: |
| Original Qwen3.5-0.8B | 52.31% | 4 of 16 |
| Adapter distilled from the particle slider | 50.38% | 1 of 16 |

The nine-task check contains 626 examples. The math check allowed 1,024 generated
tokens per answer; every original-model and particle-student answer reached that
limit. It also used a different prompting setup from the full Delta League
protocol. A separate four-question check of the particle teacher was too small
and similarly truncated to establish its quality.

These results do not demonstrate an improvement over the original model.
The exported files load correctly, but that does not establish model quality.
**We will not submit unless a particle candidate demonstrates a clear win over
the original model under matched evaluation conditions.**

## Code, artifacts, and reproduction

- [Technical details and reproduction commands](docs/technical.md): installation,
  particle training, the separate supervised comparison, export, and evaluation.
- [Complete experiment record](https://github.com/HyperGAN/qwen35-particle-sliders/blob/97f5d7e9d648c4f4408a0a4770e630b1a2bffe2e/evidence/final-experiment.json): scores, settings,
  source versions, and artifact hashes for the historical experiment.
- [Experimental model files](https://github.com/HyperGAN/qwen35-particle-sliders/releases/tag/v0.1.0):
  saved particle teacher, distilled adapter, and supervised comparison adapter.
  These are research artifacts; they are not recommended submissions.
- [Closed research PR](https://github.com/ilblackdragon/deltaleague/pull/13): the
  earlier research record and notice explaining why nothing was submitted.

The training code is in [training.py](src/qwen35_sliders/training.py), the slider
modules are in [host.py](src/qwen35_sliders/host.py), and the particle search
settings are in [configs/search.json](configs/search.json). Source attribution
and dependency versions are in [NOTICE.md](NOTICE.md).


## Qualification for new particle training

A native training owner supplies the shared `CandidateGuard` for text and a
finished-output probe through `train_particle(..., guard=..., finished_probe=...)`.
The probe receives the runner, its current slider, and the committed FULL
checkpoint identity. The owner retains the actual finished text and preserves
the live model and RNG during observation. Assessments happen at the quarter
boundaries. To resume, supply the exact `assessed-full-*.pt` file that passed
at that boundary and choose a new output directory to preserve earlier artifacts. The search API takes a `guard_for(config)` callback and the
same probe, and checks the final assessed FULL checkpoint before selection.

For fresh paired runs, Export v2 uses training prompts to calibrate the up
projections after the FULL checkpoint is saved. The probe also sees the
reopened `particle.safetensors` with its own file identity. This is the
teacher for student fitting and development metrics. Keep the adjacent
`particle.safetensors.export-v2.json` receipt with it. Both the distilled
adapter and linear deltas record the teacher's SHA-256 hash.

A native finished-text qualification and probe still need to be bound for
this deployment. Native training without them fails before loading the model.

## Scheduled strength for local math evaluation

`qwen35-slider evaluate-math` accepts `--step-gains` with a JSON array of
`--max-tokens` gains when using a nonlinear RAW `--teacher`. The first gain
applies during prompt prefill. Later gains follow the native KV-cache positions.
Each response records the strengths applied through native termination. Use
the same benchmark slice, seed and generation settings for matched comparisons.
The native CPU generation fixture verifies gain order. Pretrained answer gains
are pending.

### Activation-dependent strength

Pass an explicit calibration plan and a local wheel built from shared
[core #269](https://github.com/HyperGAN/particle-sliders/pull/269). The evaluator
verifies the two standalone steering modules by source hash and keeps the
installed training and RAW loader pin used by existing checkpoints.

```sh
qwen35-slider evaluate-math --workspace "$WORKSPACE" --output "$REPORT" \
  --strength "$CALIBRATED_STRENGTH" --steering-plan "$STEERING_PLAN_JSON" \
  --steering-core "$CORE_269_WHEEL"
```

The plan supplies `layer`, `evidence_ref`, `method`, and `intervention`.
`layer` is the zero-based native decoder-input layer and `evidence_ref` points
to the fitting or calibration evidence for that layer and base. Supply the
unit `direction` and the calibrated `parameter` for `cfp` or `clabs`. CFP's
parameter is its alignment threshold. CLABS's parameter is its bias, and its
plan also supplies `seed` and all shared `CLABSParameters` in `clabs`.
`random` takes a measured matching firing rate and explicit seed. A direct
random edit also needs a direction. For direct residual gates, optional
`preserve_norm` and `projection_bounds` enable the paper's corrections.

With `intervention` set to `residual`, the edit acts on the final row of
prefill that predicts the first response token and on each subsequent cached
row. Use `method` set to `s_psr` with `weights` and `weights_sha256` for a
fitted shared `PromptSteering` state dictionary in safetensors format. Declare
`weights_kind` as `raw` and `ema_decay` as `null`. `weights` is relative to
the plan. The file contains `probe.weight`, `probe.bias`, and
`direction.weight` for the selected decoder width.

The separate `raw_adapter` intervention requires `--teacher` and reads layer
0 before its adapter projections. Prefill stays OFF and each later answer
prediction uses one gate decision for the whole RAW adapter. This applies
the shared gate to the existing adapter's edit. Use a separate OFF run and
recorded fixed-strength replay with matched inputs. Direct residual plans run
on the frozen base. Use each plan independently of `--step-gains`, merged
deltas, and norm edits.

Each answer records actual cache positions, effective strengths, and gate
usage through native EOS. Each report records the plan digest, shared source
revision and supplied evidence reference. Fit direction or PSR before
evaluation. Choose the gate's budget on disjoint active calibration
rollouts, then compare finished answers on matched held-out cases. No
Qwen3.5 adaptive gains have been measured in the managed native runtime.
[Shared equations and calibration](https://github.com/HyperGAN/particle-sliders/blob/b1f780decc516808cfd3019d5e5b674457161f86/docs/strength-schedules.md).

## Merge Qwen3.5 nonlinear teacher adapters

Install this package with `pip install ".[merge]"`. Create one safetensors file containing the independently routed sources and their signed strengths.

```sh
particle-slider-merge --model qwen-3.5 --slider first.pt 0.75 --slider second.pt -0.4 --out merged.safetensors
```

Use the result as `--teacher merged.safetensors` with the existing evaluation commands. Legacy safetensors teachers must retain their original sibling `contract.json` and `result.json` when creating the merge. The merged file embeds those receipts. The original Qwen3.5 parent and target order are checked at load. Outer strength zero bypasses the merged effect. This exact representation retains the native parameter banks and uses approximately their combined storage.
