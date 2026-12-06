"""Scope a nonlinear particle teacher to an evaluation and restore model hooks."""
from contextlib import contextmanager
import json

from safetensors import safe_open
from safetensors.torch import load_file

from .host import Slider
from .cycle28 import LEGACY, PROFILE, WinnerSlider, runtime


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
        if profile == PROFILE and json.loads(meta["engine"]) != api.identity:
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
            yield (api.identity, slider) if expose_slider else api.identity
    finally:
        slider.close()
