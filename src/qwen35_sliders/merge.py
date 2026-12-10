"""Exact independently routed Qwen3.5 teacher racks."""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .data import digest
from .host import Slider, targets
from .cycle28 import LEGACY, PAIRED, PROFILE, WinnerSlider, runtime

MODEL = "qwen-3.5"


def _base(identity):
    workspace = identity["workspace"]
    if workspace.get("model_id") != "qwen35-08b-v1" or not identity.get("parent"):
        raise ValueError("Expected a versioned Qwen3.5-0.8B parent")
    return {"model_id": workspace["model_id"], "parent": identity["parent"]}


def _packet(path):
    from .host import LANGUAGE
    path = Path(path)
    if path.suffix == ".pt":
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if raw.get("weights") != "raw" or raw.get("ema_decay") is not None:
            raise ValueError("Expected Qwen3.5 RAW adapter weights")
        meta = raw["metadata"]
        if not str(meta.get("protocol", "")).startswith("Qwen35-"):
            raise ValueError("Unexpected Qwen3.5 RAW protocol")
        identity, names, state = meta["model_identity"], meta["targets"], raw["network"]
    else:
        with safe_open(str(path), framework="pt") as fp:
            meta = fp.metadata() or {}
        if meta.get("weights_kind") != "raw":
            raise ValueError("Expected a nonlinear Qwen3.5 RAW teacher")
        if "model_identity" in meta:
            identity, names = json.loads(meta["model_identity"]), json.loads(meta["targets"])
        else:
            result = json.loads((path.parent / "result.json").read_text())
            contract = path.parent / "contract.json"
            if result["raw_sha256"] != digest(path) or result["contract_sha256"] != digest(contract):
                raise ValueError("Legacy teacher or contract differs from its training receipt")
            values = json.loads(contract.read_text())
            identity, names = values["identity"], values["names"]
        state = load_file(str(path))
    profile = meta.get("profile", LEGACY)
    if profile not in (LEGACY, *PAIRED):
        raise ValueError("Unknown Qwen3.5 adapter profile")
    modern = profile in PAIRED
    shared = profile == PROFILE  # joint2: per-branch routers, one shared width-384 net
    rank, width, count = (16, 384 if shared else 96, 256) if modern else (8, 48, 128)
    routing = "routed" if modern else "bridge"
    if (not isinstance(names, list) or not names or len(names) != len(set(names))
            or not all(isinstance(n, str) and LANGUAGE.fullmatch(n) for n in names)
            or tuple(state["particles"].shape) != (count, 4)):
        raise ValueError("Invalid Qwen3.5 target order or particle bank")
    expected = {"particles"}

    def routed_mlp(prefix, widths):
        for layer, (a, b) in enumerate(zip(widths, widths[1:])):
            k = f"{prefix}.{2 * layer}"
            if tuple(state[k + ".weight"].shape) != (b, a) or tuple(state[k + ".bias"].shape) != (b,):
                raise ValueError("Invalid Qwen3.5 routed MLP")
            expected.update((k + ".weight", k + ".bias"))

    if shared:
        routed_mlp("net.net", [rank + 4, width, width, width, rank])
    for i in range(len(names)):
        p = f"branches.{i}."
        down, up = state[p + "down.weight"], state[p + "up.weight"]
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] != rank or up.shape[1] != rank:
            raise ValueError("Invalid Qwen3.5 projections")
        expected.update((p + "down.weight", p + "up.weight"))
        if shared:
            routed_mlp(p + "router", [rank, 16, 16, 16, 4])
            continue
        for part, widths in [("router", [rank, 16, 16, 16, 4]), ("net", [rank + 4, width, width, width, rank])]:
            routed_mlp(f"{p}{routing}.{part}", widths)
    if set(state) != expected or not all(v.is_floating_point() and v.isfinite().all() for v in state.values()):
        raise ValueError("Invalid tensor set or nonfinite Qwen3.5 teacher")
    return state, _base(identity), names, profile


def _identity(path, model):
    if model != MODEL:
        raise ValueError("Expected the Qwen3.5 model")
    state, base, names, profile = _packet(path)
    signature = {"base": base, "targets": names, "schema": {k: list(v.shape) for k, v in state.items()}}
    if profile in PAIRED:
        signature["profile"] = profile
    return signature


def _companions(path):
    if path.suffix == ".safetensors":
        with safe_open(str(path), framework="pt") as fp:
            if "model_identity" not in (fp.metadata() or {}):
                return [path.parent / "contract.json", path.parent / "result.json"]
    return []


def merge(request):
    from particle_slider_merging.union import write_union
    if request["model"] not in ('qwen-3.5', 'qwen35', 'qwen3.5', 'qwen35-particle-sliders'):
        raise ValueError("Unknown qwen-3.5 product")
    return write_union(dict(request, model=MODEL), validate=_identity, companions=_companions)


class TeacherRack:
    def __init__(self, sources, identity):
        self.sources = sources
        self.identity = identity

    @contextmanager
    def scaled(self, strength):
        with ExitStack() as stack:
            for slider, weight in self.sources:
                stack.enter_context(slider.scaled(strength * weight))
            yield self


@contextmanager
def apply(model, path, api, identity, *, upstream=None):
    from particle_slider_merging.union import open_rack
    with ExitStack() as stack:
        leaves = stack.enter_context(open_rack([(path, 1.)], model=MODEL))
        sources = []
        for src, weight in leaves:
            state, base, names, profile = _packet(src)
            leaf_api = api or runtime(profile, upstream)
            if identity is None or base != _base(identity):
                raise ValueError("The Qwen3.5 parent differs from the trained teacher")
            if profile in PAIRED:
                slider = WinnerSlider(model, profile=profile)
                if names != slider.names:
                    slider.close()
                    raise ValueError("Qwen3.5 cycle28 projection order differs from the current model")
            else:
                for scope in ("all", "attention"):
                    if names == list(targets(model, scope)):
                        break
                else:
                    raise ValueError("Qwen3.5 projection order differs from the current model")
                slider = Slider(model, leaf_api, scope=scope)
            stack.callback(slider.close)
            slider.load_state_dict(state, strict=True)
            sources.append((slider, weight))
        yield TeacherRack(sources, leaf_api.identity)


class NativeTeacher:
    """Run the loaded Delta League backend under the merged teacher's global strength."""

    def __init__(self, runner, rack, generation):
        self.runner = runner
        self.rack = rack
        self.generation = generation

    def render(self, *, prompt, strength=1., seed=0, generation=None):
        with self.rack.scaled(strength), torch.inference_mode():
            return self.runner.generate(prompt, dict(self.generation, **(generation or {})), seed)


@contextmanager
def open_inference(artifact, *, options, operation="render"):
    from delta_cli.local import read_workspace
    from .training import load_host

    if operation != "render" or set(options) - {"workspace", "device", "upstream"}:
        raise ValueError("Expected the Qwen3.5 workspace and a native render")
    root, _, configuration, _ = read_workspace(options["workspace"])
    runner, identity = load_host(root, options.get("device", "cuda"))
    with apply(runner.model, artifact, None, identity, upstream=options.get("upstream")) as rack:
        yield NativeTeacher(runner, rack, configuration["generation"])


merge.open_inference = open_inference
