"""Native random-weight Qwen3.5 hybrid transfer; no pretrained quality claim."""
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

from qwen35_sliders import training
from qwen35_sliders.candidate import archived_engines, applied_teacher
from qwen35_sliders.host import hidden
from qwen35_sliders.cycle28 import CYCLE28, PROFILE, WinnerSlider, runtime


def native_model():
    torch.manual_seed(51)
    config = Qwen3_5TextConfig(vocab_size=32, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"], use_cache=False)
    config._attn_implementation = "eager"
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = Qwen3_5TextModel(config).eval().requires_grad_(False)
    return model


@pytest.mark.parametrize("profile", [PROFILE, CYCLE28])
def test_paired_raw_loads_with_original_engine_receipt(tmp_path, profile):
    model = native_model()
    ids = [4, 5, 1]
    with torch.no_grad():
        baseline = hidden(model, ids)
        slider = WinnerSlider(model, profile=profile)
        try:
            for branch in slider.branches:
                branch.up.weight.fill_(0.05)
            with slider.scaled(1.0):
                expected = hidden(model, ids)
            weights = slider.state_dict()
            names = slider.names
        finally:
            slider.close()
        assert not torch.equal(expected, baseline)

        current = runtime(profile).identity
        assert current["particlegan_version"] == "0.18.1"
        raw = tmp_path / "slider.safetensors"
        metadata = dict(profile=profile, weights_kind="raw", targets=json.dumps(names))
        archived = archived_engines(profile)
        assert archived[0]["profile"] == profile
        assert [record["particlegan_version"] for record in archived[:2]] == ["0.18.0", "0.17.0"]
        for engine in (current, *archived):
            save_file(weights, raw, metadata=dict(metadata, engine=json.dumps(engine)))
            with applied_teacher(model, raw, 1.0) as recorded:
                assert recorded == engine
                torch.testing.assert_close(hidden(model, ids), expected, rtol=0, atol=0)
            torch.testing.assert_close(hidden(model, ids), baseline, rtol=0, atol=0)
        for foreign in (dict(current, particlegan_sources_sha256="foreign"),
                        dict(archived[0], core_sources=current["core_sources"])):
            save_file(weights, raw, metadata=dict(metadata, engine=json.dumps(foreign)))
            with pytest.raises(ValueError, match="different engine cohort"), applied_teacher(model, raw, 1.0):
                pytest.fail("Unrecognized RAW provenance was admitted")


def test_default_native_train_full_and_raw_reload(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    model = native_model()
    rows = [dict(ids=[1, 2, 3], positive_ids=[1, 2, 6]), dict(ids=[1, 7, 4], positive_ids=[1, 7, 8])]
    data = tmp_path / "data.json"
    data.write_text(json.dumps({k: [dict(prompt=k + str(i)) for i in range(2)]
                               for k in ("train", "dev", "calibration")}))
    monkeypatch.setattr(training, "token_rows", lambda *args, **kw: rows)
    identity = dict(parent="tiny-random", workspace=dict(model_id="qwen35-08b-v1"))
    runner = (SimpleNamespace(model=model, tokenizer=None), identity)
    config = dict(output=str(tmp_path / "run"), data=str(data), device="cpu", cpu_threads=1,
                  steps=2, batch=2, checkpoint_every=1, calibration_rows=16)
    result = training.train_particle(config, runner=runner)
    assert result["completed_steps"] == 2
    output = tmp_path / "run"
    full = torch.load(output / "continuation.pt", weights_only=True)
    recipe = full["contract"]["formulation"]
    assert (recipe["pg_version"], recipe["sigma"], recipe["response_scale"]) == ("0.18.1", .15, 1.)
    assert full["contract"]["geometry"]["spectral_norm"]
    assert PROFILE == full["contract"]["geometry"]["formulation"] == "particle-joint2-r16-v1"
    assert full["contract"]["geometry"]["critic"] == "joint2" and full["contract"]["geometry"]["shared_net"]
    assert len(full["contract"]["names"]) == 6
    assert all(gate not in " ".join(full["contract"]["names"]) for gate in ("in_proj_z", "in_proj_a", "mlp"))
    raw = output / "particle.safetensors"
    with safe_open(raw, framework="pt") as f:
        assert f.metadata()["profile"] == PROFILE
        assert tuple(f.get_tensor("particles").shape) == (256, 4)
    off = hidden(model, [4, 5, 1]).detach()
    slider = WinnerSlider(model)
    try:
        slider.load_state_dict(full["game"]["network"], strict=True)
        with slider.scaled(1.):
            expected = hidden(model, [4, 5, 1]).detach()
    finally:
        slider.close()
    with applied_teacher(model, raw, 1., model_identity=identity):
        assert torch.equal(hidden(model, [4, 5, 1]), expected)
    assert torch.equal(hidden(model, [4, 5, 1]), off)
    assert not torch.equal(expected, off)
    restored = training.train_particle(dict(config, resume=str(output / "continuation.pt"),
        output=str(tmp_path / "restored")), runner=runner)
    assert restored["raw"] == result["raw"]
