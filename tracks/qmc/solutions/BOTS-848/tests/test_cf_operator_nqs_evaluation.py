import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scalable_v1.audit import sha256_file, verify_manifest
from scalable_v1.protocol import load_protocol
from scalable_v1.routes.cf_operator_nqs.evaluation import (
    CFOperatorDiagnosticProvider,
    CFOperatorStateHandle,
    load_checkpoint_parameters,
    load_resource_metrics,
    _relative_residual,
    factory,
)
from prepare_cf_operator_nqs_evaluation import prepare_evaluation_manifest


PROTOCOL_SHA = "716383e208a186c338b1f2b8a15257b7708c176cc90811d24b1930e477f33f95"


def frozen_protocol():
    return replace(load_protocol(), sha256=PROTOCOL_SHA)


class FakeModel:
    n_electrons = 6
    two_q = 15

    def __init__(self) -> None:
        self.calls = []

    def amplitudes(self, configs):
        values = np.asarray(configs)
        self.calls.append(len(values))
        base = 1.0 + np.sum(values.real, axis=(1, 2)) * 0.0
        return np.stack([base * (index + 1) for index in range(6)], axis=1)


class FakeSampler:
    last_kwargs = None

    def __init__(self, **kwargs):
        type(self).last_kwargs = kwargs
        self.model = kwargs["model"]

    def sample(self, *, batch_size):
        class Batch:
            configurations = np.ones((batch_size, 6, 2), dtype=np.complex128)

        return Batch()


def checkpoint(path: Path, *, seed=848, update=2048, protocol=PROTOCOL_SHA, parameters=None):
    if parameters is None:
        parameters = np.ones(452)
    np.savez(
        path,
        update=np.asarray(update),
        training_seed=np.asarray(seed),
        parameters=np.asarray(parameters),
        protocol_sha256=np.asarray(protocol),
        checkpoint_selection=np.asarray("final_update"),
    )


def resource(path: Path, **overrides):
    payload = {
        "protocol_sha256": PROTOCOL_SHA,
        "training_seed": 848,
        "platform": "cpu",
        "placement": "remote",
        "wall_seconds": 100.0,
        "peak_rss_bytes": 1234,
        "peak_vram_bytes": 0,
        "checkpoint_bytes": 5678,
        "estimator_evaluations": 99,
        "effective_sample_size": 0.0,
        "n8_smoke_complete": True,
        "n8_to_n6_time_ratio": 2.0,
        "n8_to_n6_memory_ratio": 1.5,
        "device_fingerprint": "cpu-test",
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(
    ("field", "value"),
    (("seed", 1848), ("update", 2047), ("protocol", "bad")),
)
def test_checkpoint_metadata_mismatch_is_rejected(tmp_path: Path, field: str, value):
    values = {"seed": 848, "update": 2048, "protocol": PROTOCOL_SHA}
    values[field] = value
    path = tmp_path / "checkpoint.npz"
    checkpoint(path, **values)
    with pytest.raises(ValueError, match=field if field != "protocol" else "protocol"):
        load_checkpoint_parameters(path, training_seed=848, protocol_sha256=PROTOCOL_SHA)


def test_state_handle_has_sector_metadata_single_chain_and_chunked_operations():
    model = FakeModel()
    state = CFOperatorStateHandle(
        model=model,
        sector_index=4,
        sampler_factory=FakeSampler,
        logpsi_chunk_size=2,
    )
    assert (state.l, state.m, state.label) == (2, 1, "cf-operator-nqs-l2-m+1")
    batch = state.sample(3, 91)
    assert (batch.n_samples, batch.seed, batch.burn_in_steps) == (3, 91, 1024)
    assert FakeSampler.last_kwargs["chains"] == 1
    assert FakeSampler.last_kwargs["burn_in_sweeps"] == 1024
    rng = np.random.default_rng(5)
    configs = rng.normal(size=(5, 6, 2)) + 1j * rng.normal(size=(5, 6, 2))
    configs /= np.linalg.norm(configs, axis=-1, keepdims=True)
    assert state.logpsi(configs).shape == (5,)
    assert model.calls == [2, 2, 1]
    assert np.all(state.local_l2(configs) == 6.0)
    assert np.all(np.isfinite(state.local_energy(configs)))
    ground = CFOperatorStateHandle(model=model, sector_index=0, sampler_factory=FakeSampler)
    assert (ground.l, ground.m) == (0, 0)
    assert np.all(ground.local_l2(configs) == 0.0)


def test_factory_requires_all_environment_variables(monkeypatch: pytest.MonkeyPatch):
    for name in ("ROUTE_C_CHECKPOINT", "ROUTE_C_RESOURCE_RECORD", "ROUTE_C_JAX_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="ROUTE_C_CHECKPOINT"):
        factory(frozen_protocol(), 848)


@pytest.mark.parametrize("override", ({"n8_smoke_complete": False}, {"training_seed": 1848}, {"platform": "gpu"}))
def test_resource_record_mismatch_or_incomplete_smoke_is_rejected(tmp_path: Path, override):
    path = tmp_path / "resource.json"
    resource(path, **override)
    with pytest.raises(ValueError):
        load_resource_metrics(path, training_seed=848, protocol_sha256=PROTOCOL_SHA, platform="cpu")


def test_factory_rejects_resource_path_not_bound_by_verified_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    checkpoint_path = tmp_path / "checkpoint.npz"
    checkpoint(checkpoint_path)
    resource_path = tmp_path / "resource.json"
    resource(resource_path)
    verified_resource = tmp_path / "verified-resource.json"
    resource(verified_resource)
    monkeypatch.setenv("ROUTE_C_CHECKPOINT", str(checkpoint_path))
    monkeypatch.setenv("ROUTE_C_RESOURCE_RECORD", str(resource_path))
    monkeypatch.setenv("ROUTE_C_JAX_PLATFORM", "cpu")
    with pytest.raises(ValueError, match="resource.*verified manifest"):
        factory(
            frozen_protocol(),
            848,
            verified_artifacts={
                "checkpoint": checkpoint_path,
                "resource_record": verified_resource,
            },
        )


class BrokenProbeModel(FakeModel):
    def amplitudes(self, configs):
        values = np.asarray(configs)
        particle_sensitive = 1.0 + 0.25 * values[:, 0, 0]
        orientation_sensitive = 1.0 + 0.2 * values[:, :, 0].sum(axis=1)
        base = particle_sensitive * orientation_sensitive
        return np.stack([base * (index + 1) for index in range(6)], axis=1)


def test_diagnostics_detect_broken_exchange_and_rotation_model():
    provider = CFOperatorDiagnosticProvider(
        model=BrokenProbeModel(),
        family=object(),
        ladder_residual_fn=lambda tower: 0.0,
    )
    result = provider.evaluate(None, seed=12, swap_probes=3, rotation_probes=3)
    assert result["particle_swap_residual"] > 1.0e-6
    assert result["finite_rotation_residual"] > 1.0e-6
    assert np.all(np.isfinite(list(result.values())))


def test_diagnostics_detect_local_u1_breaking_and_report_ladder_probe():
    provider = CFOperatorDiagnosticProvider(
        model=BrokenProbeModel(),
        family=object(),
        ladder_residual_fn=lambda tower: 0.125,
    )
    result = provider.evaluate(None, seed=29, swap_probes=2, rotation_probes=3)
    assert result["lll_residual"] > 1.0e-6
    assert result["tower_ladder_residual"] == pytest.approx(0.125)


def test_relative_residual_is_scale_stable_for_identical_tiny_vectors():
    tiny = np.asarray([1.0e-200 + 1.0e-200j, -1.0e-200j])
    assert _relative_residual(tiny, tiny.copy()) == 0.0
    with pytest.raises(ValueError, match="zero amplitudes"):
        _relative_residual(np.zeros(2), np.zeros(2))


def write_run(run_dir: Path, *, zero_ground=False, lines=2048):
    run_dir.mkdir()
    parameters = np.ones(452)
    if zero_ground:
        parameters[192:322] = 0.0
    checkpoint(run_dir / "checkpoint.npz", parameters=parameters)
    np.savez(
        run_dir / "optimizer-state.npz",
        update=np.asarray(2048),
        training_seed=np.asarray(848),
        first_moment=np.ones(452),
        second_moment=np.ones(452),
        beta1=np.asarray(0.9),
        beta2=np.asarray(0.999),
        epsilon=np.asarray(1.0e-8),
    )
    resource(run_dir / "resource-record.json")
    parameter_norm = float(np.linalg.norm(parameters))
    with (run_dir / "training.jsonl").open("w", encoding="utf-8") as handle:
        for update in range(1, lines + 1):
            handle.write(json.dumps({
                "schema": "route-c-training-update-v1",
                "protocol_sha256": PROTOCOL_SHA,
                "training_seed": 848,
                "update": update,
                "optimizer_updates": 2048,
                "batch_size_per_sector": 512,
                "sector_energies": [1.0, 2.0, 2.0, 2.0, 2.0, 2.0],
                "ground_energy": 1.0,
                "excited_energy": 2.0,
                "gap": 1.0,
                "l2_expectations": [0.0, 6.0, 6.0, 6.0, 6.0, 6.0],
                "raw_gradient_norm": 1.0,
                "clipped_gradient_norm": 1.0,
                "parameter_norm": parameter_norm,
                "samplers": [
                    {
                        "sector": sector,
                        "proposals": 10,
                        "accepted": 5,
                        "acceptance_rate": 0.5,
                    }
                    for sector in range(6)
                ],
                "checkpoint": update % 128 == 0,
                "checkpoint_selection": "final_update",
            }) + "\n")


def test_prepare_rejects_incomplete_log_and_zero_operator_head(tmp_path: Path):
    incomplete = tmp_path / "incomplete"
    write_run(incomplete, lines=2047)
    with pytest.raises(ValueError, match="2048"):
        prepare_evaluation_manifest(incomplete, project_root=Path(__file__).parents[5], attempt="test", protocol=frozen_protocol(), resource_record=incomplete / "resource-record.json")
    degenerate = tmp_path / "degenerate"
    write_run(degenerate, zero_ground=True)
    with pytest.raises(ValueError, match="operator coefficients"):
        prepare_evaluation_manifest(degenerate, project_root=Path(__file__).parents[5], attempt="test", protocol=frozen_protocol(), resource_record=degenerate / "resource-record.json")


def test_prepare_rejects_nonzero_raw_heads_with_zero_actual_coefficients(tmp_path: Path):
    run_dir = tmp_path / "zero-coefficients"
    write_run(run_dir)
    parameters = np.zeros(452)
    parameters[192:320] = 1.0
    parameters[322:450] = 1.0
    checkpoint(run_dir / "checkpoint.npz", parameters=parameters)
    with pytest.raises(ValueError, match="operator coefficients"):
        prepare_evaluation_manifest(
            run_dir,
            project_root=Path(__file__).parents[5],
            attempt="test",
            protocol=frozen_protocol(),
            resource_record=run_dir / "resource-record.json",
        )


def test_prepare_rejects_metadata_only_training_log(tmp_path: Path):
    run_dir = tmp_path / "metadata-only"
    write_run(run_dir)
    with (run_dir / "training.jsonl").open("w", encoding="utf-8") as handle:
        for update in range(1, 2049):
            handle.write(
                json.dumps(
                    {
                        "protocol_sha256": PROTOCOL_SHA,
                        "training_seed": 848,
                        "update": update,
                        "checkpoint": update % 128 == 0,
                        "checkpoint_selection": "final_update",
                    }
                )
                + "\n"
            )
    with pytest.raises(ValueError, match="schema"):
        prepare_evaluation_manifest(
            run_dir,
            project_root=Path(__file__).parents[5],
            attempt="test",
            protocol=frozen_protocol(),
            resource_record=run_dir / "resource-record.json",
        )


def test_prepare_rejects_optimizer_constants_and_checkpoint_log_norm_mismatch(tmp_path: Path):
    bad_optimizer = tmp_path / "bad-optimizer"
    write_run(bad_optimizer)
    np.savez(
        bad_optimizer / "optimizer-state.npz",
        update=np.asarray(2048),
        training_seed=np.asarray(848),
        first_moment=np.ones(452),
        second_moment=np.ones(452),
        beta1=np.asarray(0.8),
        beta2=np.asarray(0.999),
        epsilon=np.asarray(1.0e-8),
    )
    with pytest.raises(ValueError, match="beta1"):
        prepare_evaluation_manifest(
            bad_optimizer,
            project_root=Path(__file__).parents[5],
            attempt="test",
            protocol=frozen_protocol(),
            resource_record=bad_optimizer / "resource-record.json",
        )

    bad_norm = tmp_path / "bad-norm"
    write_run(bad_norm)
    log_path = bad_norm / "training.jsonl"
    rows = log_path.read_text(encoding="utf-8").splitlines()
    final = json.loads(rows[-1])
    final["parameter_norm"] += 1.0
    rows[-1] = json.dumps(final)
    log_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="parameter norm"):
        prepare_evaluation_manifest(
            bad_norm,
            project_root=Path(__file__).parents[5],
            attempt="test",
            protocol=frozen_protocol(),
            resource_record=bad_norm / "resource-record.json",
        )


def test_prepare_hashes_honest_over_budget_resource_record(tmp_path: Path):
    run_dir = tmp_path / "over-budget-resource"
    write_run(run_dir)
    resource(run_dir / "resource-record.json", wall_seconds=8000.0)
    manifest = prepare_evaluation_manifest(
        run_dir,
        project_root=Path(__file__).parents[5],
        attempt="test",
        protocol=frozen_protocol(),
        resource_record=run_dir / "resource-record.json",
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["auxiliary_artifacts"][0]["role"] == "resource_record"


def test_prepare_manifest_verifies_and_preserves_training_bytes(tmp_path: Path):
    run_dir = tmp_path / "clean"
    write_run(run_dir)
    artifacts = [run_dir / name for name in ("checkpoint.npz", "optimizer-state.npz", "training.jsonl")]
    before = {path.name: sha256_file(path) for path in artifacts}
    manifest = prepare_evaluation_manifest(
        run_dir,
        project_root=Path(__file__).parents[5],
        attempt="test",
        protocol=frozen_protocol(),
        resource_record=run_dir / "resource-record.json",
    )
    assert {path.name: sha256_file(path) for path in artifacts} == before
    result = verify_manifest(manifest, project_root=Path(__file__).parents[5], protocol=frozen_protocol(), expected_training_seed=848)
    assert result.valid, result.issues
