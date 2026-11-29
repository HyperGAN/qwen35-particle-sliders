"""Scope a nonlinear particle teacher to an evaluation and restore model hooks."""
from contextlib import contextmanager

from safetensors import safe_open
from safetensors.torch import load_file

from .host import Slider
from .upstream import load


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
        api = load(upstream)
        with apply(model, path, api, model_identity) as rack, rack.scaled(strength):
            yield (api.identity, rack) if expose_slider else api.identity
        return
    with safe_open(str(path), framework="pt", device="cpu") as artifact:
        if (artifact.metadata() or {}).get("weights_kind") != "raw":
            raise ValueError("Teacher requires explicit raw-weight provenance")
    api = load(upstream)
    slider = Slider(model, api)
    try:
        slider.load_state_dict(load_file(str(path)), strict=True)
        with slider.scaled(strength):
            yield (api.identity, slider) if expose_slider else api.identity
    finally:
        slider.close()
