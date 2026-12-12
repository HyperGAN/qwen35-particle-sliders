Fresh training uses HyperGAN/particle-sliders core at commit
9700a8efb031fb0f52380578ab9a4ec8e9c1393a and the released
HyperGAN/ParticleGAN 0.18.0 (MIT). See pyproject.toml for the dependency pins.
The preceding anima-2b-v2 cohort used core 8b5bdc5fa12877ebf9cf4a87b2dbb8f7c60c4c03
with ParticleGAN 0.16.2.
The preceding routed training cohort used ParticleGAN 0.16.0 at
0ee34a042146c8cfda9e0200783870b6b33eee83.
GAN mathematics is imported from ParticleGAN; the routed architecture and ridge
fitter are imported from particle-sliders. No GAN loss is copied into this repo.

The following attribution/pins describe the preserved v0.1.0 experiment:

This integration is MIT licensed. It executes, rather than reimplements, the
historical upstream ParticleGAN formulation and ridge distillation code.

- Reference integration: mikkel/meta-glimmer-particle-slider,
  commit 80f22afd04d0794c1408c0058ec2b5f674a27b03 (MIT).
- Shared historical formulation: HyperGAN/particle-sliders,
  commit 1f5b380d317b73779a8aeab63b6bec0093c2c65c (MIT).
- ParticleGAN dependency: 255BITS/ParticleGAN,
  commit 82b72661c03377f348ccb76de37cd4ca02d45a8d (MIT).
- Delta League CLI/scorer/artifact tools: ilblackdragon/deltaleague, version
  0.1.1. Registered Qwen weights retain their Apache-2.0 license and are not
  committed to this repository.
- GSM8K training data: openai/grade-school-math (MIT); downloaded separately,
  hash recorded in data and run contracts. No benchmark examples or raw model
  generation logs are committed here.

Current evaluation pins official Delta League source commit
d5fb6169fe6384c20077811c4860fb59874bd5b8 (package version 0.1.1), including
its unchanged paired comparison implementation. The PyPI 0.1.1 wheel omits
that command; this project does not modify the scorer to add it.
