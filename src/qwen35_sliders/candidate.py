"""Scope a nonlinear particle teacher to an evaluation and restore model hooks."""
from contextlib import contextmanager
import json

from safetensors import safe_open
from safetensors.torch import load_file

from .host import Slider
from .cycle28 import CYCLE28, LEGACY, PAIRED, PROFILE, WinnerSlider, runtime


# The paired RAW writer pinned core 8b5bdc5f and the ParticleGAN 0.16.2 wheel.
# Its tensor geometry is unchanged and the exact original receipt remains valid.
_PREVIOUS_PAIRED_ENGINE = {
    "profile": CYCLE28,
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

# The cycle28 RAW writer at core 123a1c9f (reports 0.16.0) with the ParticleGAN 0.17.0
# wheel, before the joint2 port. Core 81cd83fc changed only reference.py among these
# sources; the cycle28 tensor geometry is unchanged.
_PRE_JOINT2_PAIRED_ENGINE = {
    "profile": CYCLE28,
    "core_version": "0.16.0",
    "core_sources": {
        "anima_v2.py": "c3bc8b34fbde0dfdb72606acc14ac9eba3101d6d20d258c3c1ad67e81dc00f31",
        "anima_v2_game.py": "deba39239544c1d27697e7af0e5eec2b92aa24d5b507d38a6042cdf03ffa89c5",
        "engine.py": "83d92c417028d0eeaf9a5e4d648861429c97e174cdae1208da03ab054d91eac3",
        "initialization.py": "a6a4d793cfa7433c95830351740e3a0b2e1bf3d1eae2bc927a39b0a7d859f5c5",
        "reference.py": "2a091603c531c9a13066aad7ca9754f5412e68babb112d35c0686fa4b06780a5",
    },
    "particlegan_version": "0.17.0",
    "particlegan_sources_sha256": "c914f1e84e32fbd235fba3ef2ce961d810d13a4d598b2a524ade15e2707ae8dd",
}
_ARCHIVED_PAIRED_ENGINES = (_PREVIOUS_PAIRED_ENGINE, _PRE_JOINT2_PAIRED_ENGINE)


# Exact paired receipts from the final v17 product pin (core d19d5736).
# Only the matching profile may replay these RAW weights.
_V17_SOURCES = {
    PROFILE: {
        "joint2.py": "ee8de260250d4595eaccf8b5457f6022cefbea310c42eb20b63411a96ed5ef75",
        "joint2_game.py": "5b064a07a9ea4622bd412b8b63fcc57979dfa7a4788886b1f2d8552451709cff",
        "initialization.py": "a6a4d793cfa7433c95830351740e3a0b2e1bf3d1eae2bc927a39b0a7d859f5c5",
        "reference.py": "76bc660d83b1083b65b6968587d7a63ecef1b552a623a70e45f7625346d6c027",
        "engine.py": "83d92c417028d0eeaf9a5e4d648861429c97e174cdae1208da03ab054d91eac3"
    },
    CYCLE28: {
        "anima_v2.py": "c3bc8b34fbde0dfdb72606acc14ac9eba3101d6d20d258c3c1ad67e81dc00f31",
        "anima_v2_game.py": "deba39239544c1d27697e7af0e5eec2b92aa24d5b507d38a6042cdf03ffa89c5",
        "initialization.py": "a6a4d793cfa7433c95830351740e3a0b2e1bf3d1eae2bc927a39b0a7d859f5c5",
        "reference.py": "76bc660d83b1083b65b6968587d7a63ecef1b552a623a70e45f7625346d6c027",
        "engine.py": "83d92c417028d0eeaf9a5e4d648861429c97e174cdae1208da03ab054d91eac3"
    },
}


# Exact Unified v20 RAW receipts before the 0.18.1 performance patch (core 9700a8ef).
_V180_SOURCES = {
    PROFILE: {
        "joint2.py": "dec278a1a330ec123e9f3695cc9a517d681cfb030f0b2acb4738cc7f0ece7dd7",
        "joint2_game.py": "e92e6eb382c6b0a83b1703513e900781f0bb0cdc5be1d36e3a7831b4b20e4b19",
        "initialization.py": "9d6e47ec05787c2a23f287698257a7e713c8484b3534b371e8837a21bd87dfd7",
        "reference.py": "0c97a61475520cfe7ef52fd7380939b1f875e9e54cdaf774da1d2f914ff9e8e0",
        "engine.py": "35f04aba98aca9bfa2a4fdf2f66b40f778d4b2223cb55b1db6681b58a9320458",
        "_release.py": "db6f43d6417c734500ea4e91ea5e36d1abd3bc9f1767c02474542f214c68595d",
    },
    CYCLE28: {
        "anima_v2.py": "f191d94f357b6487f086268df3b79d144e1edcfa90a924627f972a3e8c71f825",
        "anima_v2_game.py": "a03dac1b293a1a5d79ddc90af73eae90de61d8a952838f243c84ea6c694f527e",
        "initialization.py": "9d6e47ec05787c2a23f287698257a7e713c8484b3534b371e8837a21bd87dfd7",
        "reference.py": "0c97a61475520cfe7ef52fd7380939b1f875e9e54cdaf774da1d2f914ff9e8e0",
        "engine.py": "35f04aba98aca9bfa2a4fdf2f66b40f778d4b2223cb55b1db6681b58a9320458",
        "_release.py": "db6f43d6417c734500ea4e91ea5e36d1abd3bc9f1767c02474542f214c68595d",
    },
}


def archived_engines(profile):
    v180 = dict(profile=profile, core_version="0.18.0", core_sources=_V180_SOURCES[profile],
                particlegan_version="0.18.0",
                particlegan_sources_sha256="2ff2bf68b151afe1c44821eee467d5e0050d9f89bb109563bae6ffa9aefb8ea4")
    previous = dict(profile=profile, core_version="0.17.0", core_sources=_V17_SOURCES[profile],
                    particlegan_version="0.17.0",
                    particlegan_sources_sha256="c914f1e84e32fbd235fba3ef2ce961d810d13a4d598b2a524ade15e2707ae8dd")
    return (v180, previous) + (_ARCHIVED_PAIRED_ENGINES if profile == CYCLE28 else ())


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
        if "export_policy" in meta:
            from particle_sliders.export_receipt import EXPORT_V2, verify_receipt
            if meta["export_policy"] != EXPORT_V2:
                raise ValueError("Unknown Qwen3.5 teacher export policy")
            verify_receipt(path)
    profile = meta.get("profile", LEGACY)
    api = runtime(profile, upstream)
    slider = WinnerSlider(model, profile=profile) if profile in PAIRED else Slider(model, api)
    try:
        engine = api.identity
        if profile in PAIRED:
            engine = json.loads(meta["engine"])
            admitted = (api.identity,) + archived_engines(profile)
            if engine not in admitted:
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
