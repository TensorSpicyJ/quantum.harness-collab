"""Audit and freeze completed Route C training artifacts without rewriting them."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from scalable_v1.audit import freeze_manifest, sha256_file
from scalable_v1.protocol import load_protocol
from scalable_v1.routes.cf_operator_nqs.evaluation import (
    load_checkpoint_parameters,
    load_resource_metrics,
)
from scalable_v1.routes.cf_operator_nqs.model import CFOperatorNQS
from scalable_v1.routes.cf_operator_nqs.train import (
    EXPECTED_PROTOCOL_SHA256,
    FROZEN_CHECKPOINT_SELECTION,
    FROZEN_TRAINING_SEEDS,
    FROZEN_UPDATES,
)


def _optimizer_metadata(path: Path, training_seed: int) -> None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            update = np.asarray(archive["update"]).item()
            seed = np.asarray(archive["training_seed"]).item()
            for name in ("first_moment", "second_moment"):
                values = np.asarray(archive[name])
                if values.shape != (452,) or not np.all(np.isfinite(values)):
                    raise ValueError(f"optimizer {name} is invalid")
            if "protocol_sha256" in archive and np.asarray(archive["protocol_sha256"]).item() != EXPECTED_PROTOCOL_SHA256:
                raise ValueError("optimizer protocol mismatch")
            for name, expected in (
                ("beta1", 0.9),
                ("beta2", 0.999),
                ("epsilon", 1.0e-8),
            ):
                value = np.asarray(archive[name])
                if (
                    value.shape != ()
                    or not np.isfinite(value.item())
                    or float(value.item()) != expected
                ):
                    raise ValueError(f"optimizer {name} mismatch")
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"invalid optimizer state: {error}") from error
    if seed != training_seed or update != FROZEN_UPDATES:
        raise ValueError("optimizer seed/update mismatch")


def _training_log(path: Path, training_seed: int) -> dict[str, object]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"invalid training log: {error}") from error
    if len(lines) != FROZEN_UPDATES:
        raise ValueError("training log must contain exactly 2048 lines")
    for expected_update, line in enumerate(lines, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid training log line {expected_update}") from error
        if not isinstance(row, dict):
            raise ValueError("training log rows must be objects")
        if row.get("schema") != "route-c-training-update-v1":
            raise ValueError("training log schema mismatch")
        if row.get("update") != expected_update or row.get("training_seed") != training_seed:
            raise ValueError("training log seed/update mismatch")
        if row.get("protocol_sha256") != EXPECTED_PROTOCOL_SHA256:
            raise ValueError("training log protocol mismatch")
        if row.get("checkpoint_selection") != FROZEN_CHECKPOINT_SELECTION:
            raise ValueError("training log checkpoint selection mismatch")
        if row.get("optimizer_updates") != FROZEN_UPDATES:
            raise ValueError("training log optimizer update budget mismatch")
        if row.get("batch_size_per_sector") != 512:
            raise ValueError("training log batch size mismatch")

        energies = row.get("sector_energies")
        if (
            not isinstance(energies, list)
            or len(energies) != 6
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in energies
            )
        ):
            raise ValueError("training log sector energies must be six finite values")
        ground = float(energies[0])
        excited = float(np.mean(np.asarray(energies[1:], dtype=np.float64)))
        for key, expected in (
            ("ground_energy", ground),
            ("excited_energy", excited),
            ("gap", excited - ground),
        ):
            value = row.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not math.isclose(float(value), expected, rel_tol=0.0, abs_tol=1.0e-12)
            ):
                raise ValueError(f"training log {key} is inconsistent")
        if row.get("l2_expectations") != [0.0, 6.0, 6.0, 6.0, 6.0, 6.0]:
            raise ValueError("training log L2 expectations mismatch")
        for key in ("raw_gradient_norm", "clipped_gradient_norm", "parameter_norm"):
            value = row.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"training log {key} must be finite and nonnegative")

        samplers = row.get("samplers")
        if not isinstance(samplers, list) or len(samplers) != 6:
            raise ValueError("training log must contain six sampler records")
        for sector, sampler in enumerate(samplers):
            if not isinstance(sampler, dict) or sampler.get("sector") != sector:
                raise ValueError("training log sampler sectors must be 0..5")
            proposals = sampler.get("proposals")
            accepted = sampler.get("accepted")
            rate = sampler.get("acceptance_rate")
            if (
                isinstance(proposals, bool)
                or not isinstance(proposals, int)
                or proposals < 0
                or isinstance(accepted, bool)
                or not isinstance(accepted, int)
                or not 0 <= accepted <= proposals
                or isinstance(rate, bool)
                or not isinstance(rate, (int, float))
                or not math.isfinite(float(rate))
            ):
                raise ValueError("training log sampler counters are invalid")
            expected_rate = accepted / proposals if proposals else 0.0
            if not math.isclose(
                float(rate), expected_rate, rel_tol=0.0, abs_tol=1.0e-12
            ):
                raise ValueError("training log sampler acceptance rate is inconsistent")

        checkpoint_due = expected_update % 128 == 0
        if row.get("checkpoint") is not checkpoint_due:
            raise ValueError("training log checkpoint cadence mismatch")
    return json.loads(lines[-1])


def prepare_evaluation_manifest(
    run_dir: Path,
    *,
    project_root: Path,
    attempt: str,
    resource_record: Path,
    protocol=None,
) -> Path:
    target = Path(run_dir).resolve()
    root = Path(project_root).resolve()
    checkpoint = target / "checkpoint.npz"
    optimizer = target / "optimizer-state.npz"
    training_log = target / "training.jsonl"
    with np.load(checkpoint, allow_pickle=False) as archive:
        training_seed = int(np.asarray(archive["training_seed"]).item())
    if training_seed not in FROZEN_TRAINING_SEEDS:
        raise ValueError("checkpoint seed is not frozen")
    parameters = load_checkpoint_parameters(
        checkpoint, training_seed=training_seed, protocol_sha256=EXPECTED_PROTOCOL_SHA256
    )
    model = CFOperatorNQS.initialize(
        n_electrons=6,
        two_q=15,
        hidden_width=64,
        seed=training_seed,
        action_kernel=lambda configs: (None, None),
    )
    model.set_flat_parameters(parameters)
    coefficients = (
        model.operator_coefficients(0),
        model.operator_coefficients(1),
    )
    if any(
        values.shape != (3,)
        or not np.all(np.isfinite(values))
        or np.max(np.abs(values)) <= 1.0e-8
        for values in coefficients
    ):
        raise ValueError(
            "both Route C ground/excited operator coefficients must be nonzero"
        )
    _optimizer_metadata(optimizer, training_seed)
    final_row = _training_log(training_log, training_seed)
    checkpoint_norm = float(np.linalg.norm(parameters))
    if not math.isclose(
        float(final_row["parameter_norm"]),
        checkpoint_norm,
        rel_tol=1.0e-12,
        abs_tol=1.0e-12,
    ):
        raise ValueError("checkpoint and training log parameter norm mismatch")

    resource_path = Path(resource_record).resolve()
    try:
        resource_payload = json.loads(resource_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid resource record: {error}") from error
    if not isinstance(resource_payload, dict):
        raise ValueError("resource record must be an object")
    load_resource_metrics(
        resource_path,
        training_seed=training_seed,
        protocol_sha256=EXPECTED_PROTOCOL_SHA256,
        platform=resource_payload.get("platform"),
    )

    solution_root = root / "tracks" / "qmc" / "solutions" / "BOTS-848"
    runtime_root = solution_root / "scalable_v1" / "routes" / "cf_operator_nqs"
    source_files = sorted(runtime_root.glob("*.py"))
    source_files.extend(
        [
            solution_root / "run_scalable_evaluator.py",
            solution_root / "prepare_cf_operator_nqs_evaluation.py",
            solution_root / "scalable_v1" / "contracts.py",
            solution_root / "scalable_v1" / "evaluator.py",
            solution_root / "scalable_v1" / "audit.py",
            solution_root / "scalable_v1" / "gates.py",
            solution_root / "scalable_v1" / "__init__.py",
            solution_root / "scalable_v1" / "routes" / "__init__.py",
        ]
    )
    selected_protocol = load_protocol() if protocol is None else protocol
    if selected_protocol.sha256 != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("Route C protocol SHA-256 mismatch")
    return freeze_manifest(
        run_dir=target,
        project_root=root,
        route="cf_operator_nqs",
        attempt=attempt,
        protocol=selected_protocol,
        selected_update=FROZEN_UPDATES,
        training_seed=training_seed,
        source_files=source_files,
        artifact_files={
            "checkpoint": checkpoint,
            "optimizer_state": optimizer,
            "training_log": training_log,
        },
        auxiliary_files={"resource_record": resource_path},
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--resource-record", required=True, type=Path)
    arguments = parser.parse_args(argv)
    manifest = prepare_evaluation_manifest(
        arguments.run_dir,
        project_root=arguments.project_root,
        attempt=arguments.attempt,
        resource_record=arguments.resource_record,
    )
    print(json.dumps({"manifest_path": str(manifest), "manifest_sha256": sha256_file(manifest)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "prepare_evaluation_manifest"]
