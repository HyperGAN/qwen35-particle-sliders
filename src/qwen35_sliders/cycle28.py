"""Bind Qwen3.5's native attention projections and last-token response to Anima V2."""
from pathlib import Path
from importlib.metadata import version
from types import SimpleNamespace

import torch
from torch import nn

from .host import Branch, Slider, targets
from .particle import HiddenBackend, HiddenRow

PROFILE = "anima-2b-v2"
LEGACY = "qwen35-routed-v1"


def runtime(profile, source=None):
    if profile == LEGACY:
        from .upstream import load
        return load(source)
    if profile != PROFILE:
        raise ValueError(f"Unknown Qwen3.5 particle training profile {profile!r}")
    from particle_sliders import anima_v2 as winner, fit_routed_down
    from particle_sliders.anima_v2_game import AnimaV2Game
    from particle_sliders.engine import _released_sources
    from .data import digest
    if version("particlegan") != winner.PG_VERSION:
        raise RuntimeError(f"anima-2b-v2 requires ParticleGAN {winner.PG_VERSION}")
    root = Path(winner.__file__).resolve().parent
    if source and root != Path(source).resolve() / "packages/particle-sliders-core/src/particle_sliders":
        raise ValueError("Configured upstream differs from the imported core")
    return SimpleNamespace(ConditionalParticleGAN=AnimaV2Game, fit_routed_down=fit_routed_down,
        identity=dict(profile=PROFILE, core_version=version("particle-sliders-core"),
                      core_sources={name: digest(root / name) for name in
                         ("anima_v2.py", "anima_v2_game.py", "initialization.py", "reference.py", "engine.py")},
                      particlegan_version=version("particlegan"), particlegan_sources_sha256=_released_sources()))


def qkvo(model):
    selected = targets(model, "attention")
    projections = {}
    for name, module in selected.items():
        prefix, kind, leaf = name.rsplit(".", 2)
        if ((kind == "self_attn" and leaf in {"q_proj", "k_proj", "v_proj", "o_proj"})
                or (kind == "linear_attn" and leaf in {"in_proj_qkv", "out_proj"})):
            projections[name] = module
    for group in {n.rsplit(".", 1)[0] for n in selected}:
        required = {"q_proj", "k_proj", "v_proj", "o_proj"} if group.endswith(".self_attn") else {"in_proj_qkv", "out_proj"}
        if not all(group + "." + leaf in projections for leaf in required):
            raise ValueError(f"Unsupported or incomplete Qwen3.5 attention projections in {group}")
    return projections


class WinnerSlider(Slider):
    def __init__(self, model, *, ordinary=False):
        from particle_sliders.anima_v2 import Cycle28Branch, RANK, shared_particles

        class RoutedBranch(Cycle28Branch):
            def bottleneck(self, x):
                return self.routed(self.down(x.float()), self.bank) * self.scale

            def forward(self, x):
                base = self.original(x)
                if self.strength == 0:
                    return base
                return base + (self.up(self.bottleneck(x)) * self.strength).to(base)

        nn.Module.__init__(self)
        self.ordinary, self.rank, self.scope = ordinary, RANK, "qkvo"
        self.selected = qkvo(model)
        self.names = list(self.selected)
        self.flags = [(p, p.requires_grad) for p in model.parameters()]
        self.branches = nn.ModuleList()
        if not ordinary:
            self.particles = shared_particles(device=next(model.parameters()).device)
        for module in self.selected.values():
            if ordinary:
                branch = Branch(module, None, rank=RANK, ordinary=True)
            else:
                branch = RoutedBranch(module.in_features, module.out_features).to(module.weight.device)
                object.__setattr__(branch, "bank", self.particles)
                object.__setattr__(branch, "original", module.forward)
                branch.strength = 0.
            self.branches.append(branch)
        model.eval().requires_grad_(False)
        for module, branch in zip(self.selected.values(), self.branches):
            module.forward = branch.forward


def make_game(model, slider, training, config, api):
    from particle_sliders import anima_v2 as winner
    rows = [HiddenRow(dict(ids=r["ids"]), r["target"], r["neutral"]) for r in training]
    target = torch.cat([r.target for r in rows])
    neutral = torch.cat([r.neutral for r in rows])
    critic = winner.PairedFormCritic(target.shape[1]).to(target)
    seed = config.get("seed", 7)
    initialization = None
    if not config.get("resume"):
        initialization = winner.initialize_fresh(slider, critic, seed=seed, cohort_id=PROFILE,
            source_identity=dict(model="qwen35", upstream=api.identity), particles=slider.particles)
    rates = {to: config[key] for key, to in (("lr", "lr"), ("d_lr_mult", "d_lr_mult"),
             ("particle_lr_mult", "prior_lr_mult")) if key in config}
    game = api.ConditionalParticleGAN(HiddenBackend(model, slider), rows, critic,
        conditions=winner.pair_condition(target, neutral), particles=slider.particles,
        response_domain="continuous_vector", penalty_input_domain="continuous",
        response_scale=winner.RESPONSE_SCALE, sigma=winner.SIGMA, preset=winner.PRESET,
        batch_size=config.get("batch", 4), seed=seed, total_steps=config["steps"],
        recipe_overrides=rates)
    game.fresh_initialization = initialization
    return game
