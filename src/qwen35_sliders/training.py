"""Upstream GAN callbacks and a separately labelled supervised LoRA baseline."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import save_file

from .data import digest, read_splits, token_rows, write_json
from .host import distill, linear_deltas
from .pg0160.training import load_host, metrics, prepare, prepared_identity, train_lora


def implementation_identity(profile=None):
    from .cycle28 import LEGACY
    if profile == LEGACY:
        from .pg0160.training import implementation_identity as original
        return original()
    root = Path(__file__).parent
    return {name: digest(root / name) for name in
            ("training.py", "host.py", "particle.py", "data.py", "upstream.py", "cycle28.py", "pg0160/training.py")}


def train_particle(config, *, runner=None, guard=None, finished_probe=None):
    from . import cycle28
    profile = config.get("profile", cycle28.PROFILE)
    if config.get("resume") and "profile" not in config:
        checkpoint = torch.load(config["resume"], weights_only=True, map_location="cpu", mmap=True)
        profile = checkpoint["contract"]["config"].get("profile", cycle28.LEGACY)
        del checkpoint
    if profile == cycle28.LEGACY:
        # The original trainer hashes its own source files into every FULL.
        from .pg0160.training import train_particle as original
        legacy = {k: v for k, v in config.items() if k != "profile"}
        return original(legacy, runner=runner, guard=guard, finished_probe=finished_probe)
    if profile not in cycle28.PAIRED:
        raise ValueError(f"Unknown Qwen3.5 particle training profile {profile!r}")
    if config.get("scope", "qkvo") != "qkvo":
        raise ValueError(f"{profile} requires Q/K/V/O scope")
    from particle_sliders.candidate_failure import CandidateGuard, FileRecord, GuardUnmeasured
    from particle_sliders.weight_policy import require_no_weight_ema
    require_no_weight_ema(config.get("ema_decay"))
    config = dict(config, ema_decay=None)
    fixture = runner is not None and config.get("device") == "cpu"
    if guard is not None or finished_probe is not None:
        if (not isinstance(guard, CandidateGuard) or guard.binding["media"] != "text"
                or not callable(finished_probe)):
            raise GuardUnmeasured("Qwen3.5 requires a qualified finished-text probe and candidate guard")
        guard.require_update()
    elif not fixture:
        raise GuardUnmeasured("Qwen3.5 has no bound qualified finished-text probe")
    resume_source = None
    if config.get("resume") and guard is not None:
        resume_source = FileRecord.from_path(Path(config["resume"]).resolve(strict=True))
        guard.require_selection(resume_source)
    api = cycle28.runtime(profile, config.get("upstream"))
    config["profile"] = profile
    output = Path(config["output"])
    if type(config.get("steps")) is not int or config["steps"] < 1:
        raise ValueError("Particle training requires a positive integer step budget")
    data = read_splits(config["data"], ("train", "dev", "calibration"))
    output.mkdir(parents=True)
    torch.set_num_threads(config.get("cpu_threads", 4))
    torch.manual_seed(config.get("seed", 7))
    runner, identity = load_host(config["workspace"], config.get("device", "cuda")) if runner is None else runner
    model = runner.model
    splits = {key: token_rows(runner.tokenizer, data[key], max_tokens=config.get("max_tokens", 384))
              for key in ("train", "dev", "calibration")}
    slider = cycle28.WinnerSlider(model, profile=profile)
    start = time.monotonic()
    try:
        training = prepare(model, slider, splits["train"])
        development = prepare(model, slider, splits["dev"])
        game = cycle28.make_game(model, slider, training, config, api)
        contract = dict(config=config, identity=identity, data_sha256=digest(config["data"]),
                        upstream=api.identity, formulation=game.state_dict()["config"],
                        implementation=implementation_identity(),
                        development_sha256=prepared_identity(development),
                        names=slider.names, rows={k:len(v) for k,v in splits.items()})
        contract["geometry"] = cycle28.core(profile)[0].geometry()
        contract["initialization"] = game.fresh_initialization
        completed = 0
        if config.get("resume"):
            source = resume_source.path if resume_source else config["resume"]
            if resume_source:
                resume_source.verify()
            packet = torch.load(source, map_location=next(slider.parameters()).device, weights_only=True)
            if resume_source:
                resume_source.verify()
            # Output and resume paths are operational; the training recipe must match.
            old = {k:v for k,v in packet["contract"]["config"].items() if k not in {"output", "resume"}}
            new = {k:v for k,v in config.items() if k not in {"output", "resume"}}
            if old != new or any(packet["contract"].get(key) != contract[key] for key in
                    ("data_sha256", "identity", "upstream", "implementation", "development_sha256")):
                raise ValueError("Resume recipe, runtime, data or base differs")
            if "game" not in packet:
                raise ValueError("Historical particle checkpoints require their original environment")
            contract["initialization"] = packet["contract"]["initialization"]
            game.load_state_dict(packet["game"])
            completed = packet["step"]
            if completed != game.completed_steps:
                raise ValueError("Checkpoint step differs from the actual shared-game step")
        write_json(output / "contract.json", contract)
        initial = dict(step=completed, **metrics(model, slider, development))
        write_json(output / "initial.json", initial)
        def checkpoint(step, *, assess=False):
            packet = dict(contract=contract, step=step, game=game.state_dict())
            temporary = output / "continuation.tmp"
            target = output / "continuation.pt"
            with temporary.open("wb") as stream:
                torch.save(packet, stream)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(target)
            if assess:
                retained = output / f"assessed-full-{step:06d}.pt"
                retained.hardlink_to(target)
                descriptor = os.open(output, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                source = FileRecord.from_path(retained.resolve())
                guard.check_checkpoint(source, lambda: finished_probe(runner, slider, source))
                return source
            return None

        endpoint = config["steps"]
        milestones = {(quarter * endpoint + 3) // 4 for quarter in range(1, 5)}
        approved_checkpoint = resume_source
        with (output / "metrics.jsonl").open("a") as stream:
            for step in range(completed, endpoint):
                if guard is not None:
                    guard.require_update()
                record = game.step()
                record["particle_grad_norm"] = float(slider.particles.grad.norm())
                record.update(step=step+1, elapsed_seconds=time.monotonic()-start)
                stream.write(json.dumps(record, allow_nan=False)+"\n"); stream.flush()
                assess = guard is not None and step + 1 in milestones
                if assess or (step+1) % config.get("checkpoint_every", 16) == 0 or step+1 == endpoint:
                    saved = checkpoint(step+1, assess=assess)
                    if saved is not None:
                        approved_checkpoint = saved
                    print(json.dumps({k:record[k] for k in ("step", "g_adv", "d_loss", "particle_grad_norm", "elapsed_seconds")}), flush=True)
        if guard is not None:
            approved_checkpoint.verify()
            guard.require_selection(approved_checkpoint)
        raw_metrics = metrics(model, slider, development)
        raw_path = output / "particle.safetensors"
        save_file({k:v.detach().cpu().contiguous() for k,v in slider.state_dict().items()},
                  str(raw_path), metadata={"weights_kind": "raw", "profile": profile,
                      "model_identity": json.dumps(identity), "targets": json.dumps(slider.names),
                      "engine": json.dumps(api.identity, sort_keys=True)})
        raw_sha256 = digest(raw_path)
        student, calibration = distill(slider, model, [r["ids"] for r in splits["calibration"]], api,
                                       rows=config.get("calibration_rows", 256))
        save_file(student, str(output / "distilled.safetensors"))
        write_json(output / "calibration.json", calibration)
        names = slider.names
        slider.close()
        slider = cycle28.WinnerSlider(model, ordinary=True)
        slider.load_state_dict(student, strict=True)
        student_metrics = metrics(model, slider, development)
        deltas = linear_deltas(slider)
        save_file(deltas, str(output / "deltas.safetensors"))
        result = dict(kind="particle-distilled", upstream=api.identity, metric="raw_hidden_rms",
                      steps=config["steps"], completed_steps=game.completed_steps, raw=raw_metrics,
                      selected="raw", student=student_metrics, initial=initial,
                      targets=names, elapsed_seconds=time.monotonic()-start,
                      contract_sha256=digest(output / "contract.json"),
                      raw_sha256=raw_sha256,
                      deltas_sha256=digest(output / "deltas.safetensors"))
        if approved_checkpoint is not None:
            result["assessed_full"] = asdict(approved_checkpoint)
        write_json(output / "result.json", result)
        return result
    finally:
        slider.close()
