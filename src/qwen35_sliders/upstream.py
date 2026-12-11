"""Load the shared slider engine; GAN mathematics remains in ParticleGAN."""
from importlib.metadata import version, distribution
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

REVISION = "d19d573645001a4bdffebe933d79911319965d21"
# The archived qwen35-routed-v1 cohort was stamped with the gmix raw overlay that
# winning_formulation() returned at core 317e0c1c. Later cores return the joint stamps
# and keep the gmix one behind gmix_formulation().
ARCHIVED_STAMP = "particle-gmix-1600-v2-raw"


def load(path=None):
    import particle_sliders
    import particle_sliders.formulation as formulation
    from particle_sliders import fit_routed_down
    from particle_sliders.engine import ConditionalParticleGAN, PG_VERSION, _released_sources
    from particle_sliders.readout_critic import ConditionalReadoutCritic
    if version("particle-sliders-core") != "0.17.0" or PG_VERSION != "0.17.0":
        raise RuntimeError("Install the pinned particle-sliders-core 0.17.0 / ParticleGAN 0.17.0 dependencies")
    if path is not None:
        expected = Path(path).resolve() / "packages/particle-sliders-core/src/particle_sliders"
        if Path(particle_sliders.__file__).resolve().parent != expected:
            raise ValueError("Configured upstream path differs from the installed shared core")
    provenance = json.loads(distribution("particle-sliders-core").read_text("direct_url.json") or "{}")
    actual = provenance.get("vcs_info", {}).get("commit_id")
    if actual is None:
        try:
            actual = subprocess.check_output(["git", "-C", str(Path(particle_sliders.__file__).parent),
                                               "rev-parse", "HEAD"], text=True,
                                              stderr=subprocess.DEVNULL).strip()
        except subprocess.CalledProcessError:
            raise RuntimeError("Install the shared core from the pinned Git dependency or its checkout") from None
    if actual != REVISION:
        raise RuntimeError("Installed shared-core revision differs from the project's pinned dependency")
    sources = _released_sources()
    # Rebuild archived routed teachers on their own stamp, never on the current winner.
    stamp = getattr(formulation, "gmix_formulation", formulation.winning_formulation)()
    if stamp.formulation_id != ARCHIVED_STAMP:
        raise RuntimeError(f"qwen35-routed-v1 requires the archived {ARCHIVED_STAMP} stamp")
    return SimpleNamespace(stamp=stamp, fit_routed_down=fit_routed_down,
        ConditionalParticleGAN=ConditionalParticleGAN, ConditionalReadoutCritic=ConditionalReadoutCritic,
        identity=dict(core_version="0.17.0", core_revision=REVISION,
                      particlegan_version=PG_VERSION, particlegan_sources_sha256=sources))
