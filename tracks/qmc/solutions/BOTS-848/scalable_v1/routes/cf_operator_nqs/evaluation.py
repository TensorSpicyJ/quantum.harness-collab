"""Post-training scalable-v1 adapter for the frozen Route C model."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from ...contracts import ConstructionCertificate, ResourceMetrics, SampleBatch
from .model import CFOperatorNQS
from .sampler import SU2TangentMetropolis
from .seeds import JKCFSeedFamily, _symmetric_power_rotation, tower_ladder_residual
from .train import (
    EXPECTED_PROTOCOL_SHA256,
    FROZEN_BURN_IN_SWEEPS,
    FROZEN_CHECKPOINT_SELECTION,
    FROZEN_UPDATES,
    coulomb_local_energy,
)


CHECKPOINT_ENV = "ROUTE_C_CHECKPOINT"
RESOURCE_ENV = "ROUTE_C_RESOURCE_RECORD"
PLATFORM_ENV = "ROUTE_C_JAX_PLATFORM"
PARAMETER_COUNT = 452
_M_VALUES = (-2, -1, 0, 1, 2)


def _scalar(archive: Mapping[str, Any], key: str) -> Any:
    if key not in archive:
        raise ValueError(f"checkpoint is missing {key}")
    value = np.asarray(archive[key])
    if value.shape != ():
        raise ValueError(f"checkpoint {key} must be scalar")
    return value.item()


def load_checkpoint_parameters(
    path: Path, *, training_seed: int, protocol_sha256: str
) -> np.ndarray:
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            seed = _scalar(archive, "training_seed")
            update = _scalar(archive, "update")
            protocol = _scalar(archive, "protocol_sha256")
            selection = _scalar(archive, "checkpoint_selection")
            parameters = np.asarray(archive["parameters"])
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"invalid Route C checkpoint: {error}") from error
    if seed != training_seed:
        raise ValueError("checkpoint seed mismatch")
    if update != FROZEN_UPDATES:
        raise ValueError("checkpoint update mismatch")
    if protocol != protocol_sha256:
        raise ValueError("checkpoint protocol mismatch")
    if selection != FROZEN_CHECKPOINT_SELECTION:
        raise ValueError("checkpoint selection must be final_update")
    if parameters.shape != (PARAMETER_COUNT,) or np.iscomplexobj(parameters):
        raise ValueError("checkpoint must contain exactly 452 real parameters")
    parameters = parameters.astype(np.float64, copy=True)
    if not np.all(np.isfinite(parameters)):
        raise ValueError("checkpoint parameters must be finite")
    return parameters


def _finite_number(payload: Mapping[str, Any], key: str, *, integer: bool = False):
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"resource record {key} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"resource record {key} must be finite and nonnegative")
    if integer and not number.is_integer():
        raise ValueError(f"resource record {key} must be an integer")
    return int(number) if integer else number


def load_resource_metrics(
    path: Path, *, training_seed: int, protocol_sha256: str, platform: str
) -> ResourceMetrics:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid resource record: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("resource record must be a JSON object")
    if payload.get("protocol_sha256") != protocol_sha256:
        raise ValueError("resource record protocol mismatch")
    if payload.get("training_seed") != training_seed:
        raise ValueError("resource record seed mismatch")
    if not isinstance(platform, str) or platform not in {"cpu", "gpu"}:
        raise ValueError("resource record platform must be cpu or gpu")
    if payload.get("platform") != platform:
        raise ValueError("resource record platform mismatch")
    if payload.get("n8_smoke_complete") is not True:
        raise ValueError("resource record requires completed independent N=8 smoke")
    placement = payload.get("placement")
    fingerprint = payload.get("device_fingerprint")
    if placement not in {"local", "remote"} or not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("resource record placement/device fingerprint is invalid")
    peak_vram_raw = payload.get("peak_vram_bytes")
    peak_vram = None if peak_vram_raw is None else _finite_number(payload, "peak_vram_bytes", integer=True)
    return ResourceMetrics(
        placement=placement,
        wall_seconds=_finite_number(payload, "wall_seconds"),
        peak_rss_bytes=_finite_number(payload, "peak_rss_bytes", integer=True),
        peak_vram_bytes=peak_vram,
        checkpoint_bytes=_finite_number(payload, "checkpoint_bytes", integer=True),
        estimator_evaluations=_finite_number(payload, "estimator_evaluations", integer=True),
        effective_sample_size=_finite_number(payload, "effective_sample_size"),
        n8_smoke_complete=True,
        n8_to_n6_time_ratio=_finite_number(payload, "n8_to_n6_time_ratio"),
        n8_to_n6_memory_ratio=_finite_number(payload, "n8_to_n6_memory_ratio"),
        device_fingerprint=fingerprint,
    )


class CFOperatorStateHandle:
    def __init__(
        self,
        *,
        model: object,
        sector_index: int,
        sampler_factory: Callable[..., object] = SU2TangentMetropolis,
        logpsi_chunk_size: int = 512,
    ) -> None:
        if not 0 <= int(sector_index) < 6:
            raise ValueError("sector_index must be in 0..5")
        if logpsi_chunk_size <= 0:
            raise ValueError("logpsi_chunk_size must be positive")
        self._model = model
        self._sector_index = int(sector_index)
        self._sampler_factory = sampler_factory
        self._chunk_size = int(logpsi_chunk_size)
        if self._sector_index == 0:
            self.l, self.m, self.label = 0, 0, "cf-operator-nqs-l0-m0"
        else:
            self.l, self.m = 2, _M_VALUES[self._sector_index - 1]
            self.label = f"cf-operator-nqs-l2-m{self.m:+d}"

    def sample(self, n_samples: int, seed: int) -> SampleBatch:
        if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)) or n_samples <= 0:
            raise ValueError("n_samples must be a positive integer")
        sampler = self._sampler_factory(
            model=self._model,
            sector_index=self._sector_index,
            seed=int(seed),
            chains=1,
            burn_in_sweeps=FROZEN_BURN_IN_SWEEPS,
        )
        result = sampler.sample(batch_size=int(n_samples))
        configs = np.asarray(result.configurations)
        return SampleBatch(
            configs=configs,
            n_samples=int(n_samples),
            burn_in_steps=FROZEN_BURN_IN_SWEEPS,
            seed=int(seed),
        )

    def logpsi(self, config_batch: Any) -> np.ndarray:
        configs = np.asarray(config_batch)
        if configs.ndim != 3 or configs.shape[1:] != (6, 2) or len(configs) == 0:
            raise ValueError("configs must have shape (batch, 6, 2)")
        chunks = []
        for offset in range(0, len(configs), self._chunk_size):
            amplitudes = np.asarray(self._model.amplitudes(configs[offset : offset + self._chunk_size]))
            if amplitudes.shape != (min(self._chunk_size, len(configs) - offset), 6):
                raise ValueError("model amplitudes must have shape (batch, 6)")
            selected = amplitudes[:, self._sector_index]
            with np.errstate(divide="ignore", invalid="ignore"):
                chunks.append(np.log(selected.astype(np.complex128)))
        return np.concatenate(chunks)

    def local_energy(self, config_batch: Any) -> np.ndarray:
        return coulomb_local_energy(config_batch, two_q=15)

    def local_l2(self, config_batch: Any) -> np.ndarray:
        configs = np.asarray(config_batch)
        if configs.ndim != 3:
            raise ValueError("configs must be a batch")
        return np.full(len(configs), 0.0 if self.l == 0 else 6.0)


def _random_configs(rng: np.random.Generator, count: int) -> np.ndarray:
    values = rng.normal(size=(count, 6, 2)) + 1j * rng.normal(size=(count, 6, 2))
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def _relative_residual(actual: np.ndarray, expected: np.ndarray) -> float:
    if actual.shape != expected.shape or not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        raise ValueError("diagnostic probe returned invalid amplitude shape or values")
    scale = max(float(np.max(np.abs(actual))), float(np.max(np.abs(expected))))
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError("diagnostic probe produced only zero amplitudes")
    scaled_actual = actual / scale
    scaled_expected = expected / scale
    denominator = max(
        float(np.linalg.norm(scaled_actual)),
        float(np.linalg.norm(scaled_expected)),
    )
    return float(np.linalg.norm(scaled_actual - scaled_expected) / denominator)


class CFOperatorDiagnosticProvider:
    def __init__(
        self,
        *,
        model: object,
        family: object,
        ladder_residual_fn: Callable[[Mapping[int, Any]], float] = tower_ladder_residual,
    ) -> None:
        self._model = model
        self._family = family
        self._ladder = ladder_residual_fn

    def evaluate(self, candidate, *, seed: int, swap_probes: int, rotation_probes: int):
        if swap_probes <= 0 or rotation_probes <= 0:
            raise ValueError("diagnostic probe counts must be positive")
        rng = np.random.default_rng(int(seed))

        swap_configs = _random_configs(rng, int(swap_probes))
        swapped = swap_configs.copy()
        swapped[:, [0, 1]] = swapped[:, [1, 0]]
        before = np.asarray(self._model.amplitudes(swap_configs), dtype=np.complex128)
        after = np.asarray(self._model.amplitudes(swapped), dtype=np.complex128)
        swap = _relative_residual(after, -before)

        rotation_max = 0.0
        lll_max = 0.0
        for configs in _random_configs(rng, int(rotation_probes)):
            quaternion = rng.normal(size=4)
            quaternion /= np.linalg.norm(quaternion)
            scalar, x, y, z = quaternion
            rotation = np.asarray(
                ((scalar - 1j * z, -y - 1j * x), (y - 1j * x, scalar + 1j * z)),
                dtype=np.complex128,
            )
            rotated = np.einsum("ab,nb->na", rotation, configs)[None, ...]
            original = np.asarray(self._model.amplitudes(configs[None, ...]), dtype=np.complex128)[0]
            observed = np.asarray(self._model.amplitudes(rotated), dtype=np.complex128)[0]
            expected = np.concatenate((original[:1], _symmetric_power_rotation(rotation, 2) @ original[1:]))
            rotation_max = max(rotation_max, _relative_residual(observed, expected))

            phases = rng.uniform(-np.pi, np.pi, size=6)
            phased = configs * np.exp(1j * phases)[:, None]
            observed_phase = np.asarray(self._model.amplitudes(phased[None, ...]), dtype=np.complex128)[0]
            expected_phase = original * np.exp(1j * 15 * float(np.sum(phases)))
            lll_max = max(lll_max, _relative_residual(observed_phase, expected_phase))

        tower = getattr(self._family, "generate_multiplet", lambda: {})()
        ladder = float(self._ladder(tower))
        result = {
            "lll_residual": float(lll_max),
            "particle_swap_residual": float(swap),
            "finite_rotation_residual": float(rotation_max),
            "tower_ladder_residual": ladder,
        }
        if not all(math.isfinite(value) and value >= 0.0 for value in result.values()):
            raise ValueError("diagnostics must be finite and nonnegative")
        return result


class CFOperatorCandidateAdapter:
    name = "Route C strict-LLL CF Operator-NQS"
    family = "JK CF seed plus one-layer LLL scalar operator dressing"

    def __init__(self, *, model: object, seed_family: JKCFSeedFamily, resources: ResourceMetrics):
        self._model = model
        self._seed_family = seed_family
        self._resources = resources
        self._states = tuple(CFOperatorStateHandle(model=model, sector_index=index) for index in range(6))

    def ground_state(self):
        return self._states[0]

    def generate_multiplet(self):
        return {m: self._states[index + 1] for index, m in enumerate(_M_VALUES)}

    def construction_certificate(self):
        return ConstructionCertificate(
            strict_lll=True,
            antisymmetric=True,
            scalable=True,
            trainable_parameters=PARAMETER_COUNT,
            statement=(
                "One shared Jain-Kamilla/Girvin-Jach projected L=0 seed and reduced "
                "L=2 multiplet, dressed by one coordinate-independent strict-LLL "
                "SO(3)-scalar layer S2/S3/S4."
            ),
        )

    def resource_metrics(self):
        return self._resources


def factory(protocol, training_seed: int, *, verified_artifacts: Mapping[str, Path] | None = None):
    values = {}
    for name in (CHECKPOINT_ENV, RESOURCE_ENV, PLATFORM_ENV):
        value = os.environ.get(name)
        if not value:
            raise ValueError(f"{name} is required")
        values[name] = value
    if protocol.sha256 != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("Route C protocol mismatch")
    platform = values[PLATFORM_ENV]
    if platform not in {"cpu", "gpu"}:
        raise ValueError(f"{PLATFORM_ENV} must be cpu or gpu")
    if verified_artifacts is None or "checkpoint" not in verified_artifacts:
        raise ValueError("verified manifest checkpoint is required")
    checkpoint_path = Path(values[CHECKPOINT_ENV]).resolve()
    if checkpoint_path != Path(verified_artifacts["checkpoint"]).resolve():
        raise ValueError("checkpoint environment path is not the verified manifest artifact")
    if "resource_record" not in verified_artifacts:
        raise ValueError("verified manifest resource record is required")
    resource_path = Path(values[RESOURCE_ENV]).resolve()
    if resource_path != Path(verified_artifacts["resource_record"]).resolve():
        raise ValueError("resource path is not the verified manifest artifact")
    parameters = load_checkpoint_parameters(
        checkpoint_path, training_seed=training_seed, protocol_sha256=protocol.sha256
    )
    resources = load_resource_metrics(
        resource_path, training_seed=training_seed, protocol_sha256=protocol.sha256, platform=platform
    )
    from .jax_action import build_family_action_kernel

    seed_family = JKCFSeedFamily(n_electrons=6, two_q=15)
    kernel = build_family_action_kernel(seed_family, platform=platform, sector="family")
    model = CFOperatorNQS.initialize(
        n_electrons=6, two_q=15, hidden_width=64, seed=int(training_seed), action_kernel=kernel
    )
    model.set_flat_parameters(parameters)
    candidate = CFOperatorCandidateAdapter(model=model, seed_family=seed_family, resources=resources)
    diagnostics = CFOperatorDiagnosticProvider(model=model, family=seed_family)
    return candidate, diagnostics


__all__ = [
    "CFOperatorCandidateAdapter",
    "CFOperatorDiagnosticProvider",
    "CFOperatorStateHandle",
    "factory",
    "load_checkpoint_parameters",
    "load_resource_metrics",
]
