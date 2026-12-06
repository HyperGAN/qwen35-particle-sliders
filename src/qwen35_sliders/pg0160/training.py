"""Upstream GAN callbacks and a separately labelled supervised LoRA baseline."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import save_file

from .data import digest, read_splits, token_rows, write_json
from .host import Slider, hidden, distill, linear_deltas
from .particle import make_game


def implementation_identity():
    root = Path(__file__).parent
    return {name: digest(root / name) for name in
            ("training.py", "host.py", "particle.py", "data.py", "upstream.py")}


def prepared_identity(rows):
    values = []
    for row in rows:
        entry = {key: row[key] for key in ("ids", "positive_ids")}
        for key in ("neutral", "target"):
            value = row[key].detach().float().cpu().contiguous()
            entry[key] = dict(shape=list(value.shape),
                sha256=hashlib.sha256(value.numpy().tobytes()).hexdigest())
        values.append(entry)
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def load_host(workspace, device="cuda"):
    from delta_cli.local import Runner, read_workspace, model_directory
    workspace, identity, config, metadata = read_workspace(workspace)
    with model_directory(workspace, metadata) as (path, provenance):
        runner = Runner(path, device)
    runner.model.eval().requires_grad_(False)
    return runner, dict(workspace=identity, parent=metadata["content_hash"],
                        provenance=provenance, runtime=runner.details)


@torch.no_grad()
def prepare(model, slider, rows):
    with slider.scaled(0.):
        return [dict(**row, neutral=hidden(model, row["ids"]).detach(),
                     target=hidden(model, row["positive_ids"]).detach()) for row in rows]


@torch.no_grad()
def metrics(model, slider, rows):
    def error(strength):
        with slider.scaled(strength):
            differences = torch.cat([hidden(model, row["ids"]) - row["target"] for row in rows])
            if not torch.isfinite(differences).all():
                raise FloatingPointError("Nonfinite held-out hidden error")
            squared = differences.double().square()
            return float(squared.mean().sqrt()), float(squared.sum()), differences.numel()
    off_rms, off_sse, count = error(0.)
    on_rms, on_sse, on_count = error(1.)
    if count != on_count:
        raise ValueError("ON/OFF response dimensions differ")
    return dict(off_rms=off_rms, on_rms=on_rms, off_sse=off_sse, on_sse=on_sse,
                compared_values=count, rows=len(rows))


def train_particle(config, *, runner=None, guard=None, finished_probe=None):
    from particle_sliders.candidate_failure import CandidateGuard, FileRecord, GuardUnmeasured
    from particle_sliders.weight_policy import require_no_weight_ema
    from .upstream import load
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
    api = load(config.get("upstream"))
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
    slider = Slider(model, api, scope=config.get("scope", "all"))
    start = time.monotonic()
    try:
        training = prepare(model, slider, splits["train"])
        development = prepare(model, slider, splits["dev"])
        game = make_game(model, slider, training, config, api)
        contract = dict(config=config, identity=identity, data_sha256=digest(config["data"]),
                        upstream=api.identity, formulation=game.state_dict()["config"],
                        implementation=implementation_identity(),
                        development_sha256=prepared_identity(development),
                        names=slider.names, rows={k:len(v) for k,v in splits.items()})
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
                  str(raw_path), metadata={"weights_kind": "raw"})
        raw_sha256 = digest(raw_path)
        student, calibration = distill(slider, model, [r["ids"] for r in splits["calibration"]], api,
                                       rows=config.get("calibration_rows", 256))
        save_file(student, str(output / "distilled.safetensors"))
        write_json(output / "calibration.json", calibration)
        names = slider.names
        slider.close()
        slider = Slider(model, scope=config.get("scope", "all"), ordinary=True)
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


def train_lora(config):
    """Separate supervised comparator. No claim that this is the particle objective."""
    torch.set_num_threads(config.get("cpu_threads", 4))
    torch.manual_seed(config.get("seed", 7))
    output = Path(config["output"])
    data = read_splits(config["data"], ("train", "dev"))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise FileExistsError(output)
    runner, identity = load_host(config["workspace"], config.get("device", "cuda"))
    model = runner.model
    splits = {key:token_rows(runner.tokenizer, data[key], max_tokens=config.get("max_tokens", 384)) for key in ("train", "dev")}
    slider = Slider(model, ordinary=True, scope=config.get("scope", "all"), rank=config.get("rank", 8))
    optimizer = torch.optim.AdamW(slider.parameters(), lr=config.get("lr", 1e-4), weight_decay=.01)
    write_json(output / "contract.json", dict(config=config, identity=identity, data_sha256=digest(config["data"]), names=slider.names))
    def loss(row):
        ids = torch.tensor([row["supervised_ids"]], device=next(model.parameters()).device)
        labels = ids.clone(); labels[:, :row["prompt_tokens"]] = -100
        with slider.scaled(1.):
            return model(input_ids=ids, labels=labels, use_cache=False).loss
    start = time.monotonic()
    try:
        with (output / "metrics.jsonl").open("a") as stream:
            for step in range(config["steps"]):
                optimizer.zero_grad(set_to_none=True)
                total = 0.
                accumulation = config.get("batch", 4)
                for offset in range(accumulation):
                    row = splits["train"][(step * accumulation + offset) % len(splits["train"])]
                    value = loss(row) / accumulation
                    if not torch.isfinite(value):
                        raise FloatingPointError("Nonfinite supervised loss")
                    value.backward(); total += float(value.detach())
                torch.nn.utils.clip_grad_norm_(slider.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                record = dict(step=step+1, loss=total, elapsed_seconds=time.monotonic()-start)
                stream.write(json.dumps(record)+"\n"); stream.flush()
                if (step+1) % 16 == 0:
                    print(json.dumps(record), flush=True)
            with torch.no_grad():
                development = sum(float(loss(row)) for row in splits["dev"]) / len(splits["dev"])
        save_file({k:v.detach().cpu().contiguous() for k,v in slider.state_dict().items()}, str(output / "lora.safetensors"))
        save_file(linear_deltas(slider), str(output / "deltas.safetensors"))
        result = dict(kind="supervised-lora", steps=config["steps"], dev_nll=development,
                      elapsed_seconds=time.monotonic()-start, targets=slider.names,
                      deltas_sha256=digest(output / "deltas.safetensors"))
        write_json(output / "result.json", result)
        return result
    finally:
        slider.close()
