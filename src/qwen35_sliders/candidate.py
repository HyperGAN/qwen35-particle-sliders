"""Scope a nonlinear particle teacher to an evaluation and restore model hooks."""
from contextlib import contextmanager
import json

from safetensors import safe_open
from safetensors.torch import load_file

from .host import Slider
from .cycle28 import LEGACY, PROFILE, WinnerSlider, runtime


# The paired RAW writer pinned core 8b5bdc5f and the ParticleGAN 0.16.2 wheel.
# Its tensor geometry is unchanged and the exact original receipt remains valid.
_PREVIOUS_PAIRED_ENGINE = {
    "profile": PROFILE,
    "core_version": "0.16.0",
    "core_sources": {
        "anima_v2.py": "250c0476d66b81bb43192e2487105c5d2f64f10f67b8e3c8d73bc7d043d5fa7e",
        "anima_v2_game.py": "7a2d3ada900b544b40bb3cf7706b24a622933fe2b273fb13fa520e76dae78f4c",
        "engine.py": "448ccf9080c830ac8f8f1aa01a472740d83d74d531d8d132dc0b7b225cc2a257",
        "initialization.py": "8a46884f141e8b4b2f84aa6abba1fd2c8a3f6e5ddaffa5df32350a4e762c5d56",
        "reference.py": "2c5809edd3818fab9efdd0c5234ea6b5027de5fc0130155e537950471018a371",
    },
    "particlegan_version": "0.16.2",
    "particlegan_sources_sha256": "39a1e7832f3d10abc76fab39801fdc19465b734c084875721a6256b7f4ef6a81",
}


@contextmanager
def applied_teacher(model, path, strength, upstream=None, *, expose_slider=False, model_identity=None):
    if path is None:
        yield (None, None) if expose_slider else None
        return
    try:
        from particle_slider_merging.union import is_union
    except ModuleNotFoundError as error:
        if error.name != "particle_slider_merging":
            raise
        is_union = None
    if str(path).endswith(".pt") or (is_union is not None and is_union(path)):
        from .merge import apply
        with apply(model, path, None, model_identity, upstream=upstream) as rack, rack.scaled(strength):
            yield (rack.identity, rack) if expose_slider else rack.identity
        return
    with safe_open(str(path), framework="pt", device="cpu") as artifact:
        meta = artifact.metadata() or {}
        if meta.get("weights_kind") != "raw":
            raise ValueError("Teacher requires explicit raw-weight provenance")
    profile = meta.get("profile", LEGACY)
    api = runtime(profile, upstream)
    slider = WinnerSlider(model) if profile == PROFILE else Slider(model, api)
    try:
        engine = api.identity
        if profile == PROFILE:
            engine = json.loads(meta["engine"])
            if engine not in (api.identity, _PREVIOUS_PAIRED_ENGINE):
                raise ValueError("Qwen3.5 RAW was exported from a different engine cohort")
        if "targets" in meta:
            if json.loads(meta["targets"]) != slider.names:
                raise ValueError("Teacher projection order differs")
            if model_identity is not None:
                from .merge import _base
                if _base(json.loads(meta["model_identity"])) != _base(model_identity):
                    raise ValueError("Teacher base identity differs")
        slider.load_state_dict(load_file(str(path)), strict=True)
        with slider.scaled(strength):
            yield (engine, slider) if expose_slider else engine
    finally:
        slider.close()
