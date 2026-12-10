# Training with joint2 on ParticleGAN 0.17.0

Run these commands from the repository root. New particle runs use the `particle-joint2-r16-v1` profile, the current leaderboard winner, with the shared `Joint2Game` and the released `particlegan==0.17.0`. Use a fresh output directory for each run. An unversioned FULL resumes through the original historical trainer in its pinned environment. Archived `anima-2b-v2` (cycle28) RAW exports still replay; resume a cycle28 FULL with the product revision that wrote it, since FULL checkpoints bind the product's source hashes.

## Install and prepare

Use a separate Python 3.12+ environment with a CUDA-capable PyTorch installation
for native model training. Tests use CPU fixtures.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[test,eval]'
. .venv/bin/activate
delta competition init qwen35-08b-v1 --output experiment
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/b0bb162abedc65e1fdd8e93ed090fd7598ee68bc/grade_school_math/data/train.jsonl -o gsm8k-train.jsonl
qwen35-slider prepare-gsm gsm8k-train.jsonl data/gsm-v1.json
```

Edit workspace, data and output paths in `configs/search.json` for your machine.
The model's original weights and official validation manifest stay unchanged.
Use the GPU assigned to your workload when setting `CUDA_VISIBLE_DEVICES`.

## Train particle sliders

```sh
qwen35-slider search configs/search.json
```

This runs four 32-update trials. The search evaluates the RAW nonlinear
teacher on the predeclared development questions with matched finished-answer
settings, then ranks by the mean score gain over OFF. A unique winner can start
the declared 256-update final. Tied or unmeasured trials produce a summary
without starting a final. Hidden-response errors remain diagnostics. Actual
native output health and confirmation require separate qualification.

The shared game supplies the stock unified_v17 adversarial loss, critic penalty, particle prior and optimizers. Shared-net branches have rank 16 and alpha 8, each with its own router into one shared 256×4 cloud and one shared width-384 mixing net, and target native full-attention Q/K/V/O or linear-attention packed QKV and output projections. Frozen base weights use unquantized BF16 during native training. Trainable branches use FP32 and export RAW.

Qwen supplies the final-token hidden response for each question with and without worked-solution context. One native position retains the full hidden width. The joint2 critic reads each [candidate, target, neutral] triplet in one width-128 encoder with spectral normalization on every linear layer and scores `0.5 * (J(c, t, n) - J(t, c, n))`, so the target itself scores exactly zero. Sigma is 0.15 and response scale is 1.

Each run writes its resolved upstream recipe, exact source identities, data/model
identity, metrics, particle teacher, distilled adapter, projection weight deltas
and continuation checkpoint. Continuation includes the shared game, optimizers,
regularizers and random streams for the raw weights. Old-version or
mismatched-source checkpoints are refused. `particle_grad_norm` includes the
public prior regularizer; it is not labelled an adversarial-only gradient.

The contract also records the product implementation hashes and the development
token/target identity. Results include raw double-precision ON/OFF SSE and RMS,
the number of compared values, completed steps and the contract's SHA256. Search
reuse checks these identities and the exact saved recipe before accepting a
cached result. All trials and the final must share the same OFF comparison.

## Export and verify

The particle teacher's nonlinear routing cannot merge exactly into model weights.
A linear student is fitted on separate calibration inputs using the shared ridge
fitter. Export merges that student, and checks the exported patch against the
student; it does not prove that the student equals the teacher.

```sh
qwen35-slider build --workspace experiment \
  --deltas runs/particle-search-joint2-r16-v1/final/deltas.safetensors \
  --strength 1 --output runs/particle-engine-patch
delta validate runs/particle-engine-patch
qwen35-slider verify-candidate --workspace experiment \
  --deltas runs/particle-search-joint2-r16-v1/final/deltas.safetensors \
  --patch runs/particle-engine-patch
```

## Compare against the original model

```sh
qwen35-slider evaluate-likelihood --workspace experiment --output runs/eval/base.json
qwen35-slider evaluate-likelihood --workspace experiment \
  --deltas runs/particle-search-joint2-r16-v1/final/deltas.safetensors --output runs/eval/particle.json
delta compare runs/eval/base.json runs/eval/particle.json --output runs/eval/comparison.json
```

The likelihood command uses the pinned public task selection and labels its
limited benchmark coverage. `evaluate-math` also exists; by default it uses only
16 questions, zero-shot chat and a 1,024-token cap. That is a development screen,
not the full suite's five-shot/8,192-token protocol. Report truncation and compare
both models under identical settings. `--teacher` evaluates a saved nonlinear
particle teacher separately from the student in both math and likelihood checks.
Math also accepts `--offset` within the pinned public selection and `--seed`;
these controls are included in the comparison protocol identity. See the
[goal/metric guide](goal-and-metrics.md) and the frozen evaluation-plan JSON for
development versus confirmation use.

No training/export command logs in, uploads weights or submits automatically.
Do not submit without a demonstrated win over the base. The earlier research
PR is closed.

## Historical comparison and tests

`qwen35-slider train-lora configs/lora.json` remains available to reproduce the
separate supervised comparison. It is not part of particle training or a fallback
submission. [Historical details](historical-pg82.md) describe v0.1.0 only.

```sh
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

The CPU tests perform actual shared-engine updates, frozen-base and zero-strength
checks, exact checkpoint continuation, ridge export and merged-model equivalence.
These test mechanics rather than pretrained-model quality.
