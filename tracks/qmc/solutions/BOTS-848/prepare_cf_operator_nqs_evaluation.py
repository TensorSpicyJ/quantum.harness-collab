"""Audit and freeze completed Route C training artifacts without rewriting them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from scalable_v1.audit import freeze_manifest, sha256_file
from scalable_v1.protocol import load_protocol
from scalable_v1.routes.cf_operator_nqs.evaluation import load_checkpoint_parameters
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
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"invalid optimizer state: {error}") from error
    if seed != training_seed or update != FROZEN_UPDATES:
        raise ValueError("optimizer seed/update mismatch")


def _training_log(path: Path, training_seed: int) -> None:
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
        if row.get("update") != expected_update or row.get("training_seed") != training_seed:
            raise ValueError("training log seed/update mismatch")
        if row.get("protocol_sha256") != EXPECTED_PROTOCOL_SHA256:
            raise ValueError("training log protocol mismatch")
        if row.get("checkpoint_selection") != FROZEN_CHECKPOINT_SELECTION:
            raise ValueError("training log checkpoint selection mismatch")
    if json.loads(lines[-1]).get("checkpoint") is not True:
        raise ValueError("final training log row must freeze a checkpoint")


def prepare_evaluation_manifest(run_dir: Path, *, project_root: Path, attempt: str, protocol=None) -> Path:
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
    if np.max(np.abs(parameters[192:322])) <= 1.0e-8 or np.max(np.abs(parameters[322:452])) <= 1.0e-8:
        raise ValueError("both Route C operator heads must be nonzero")
    _optimizer_metadata(optimizer, training_seed)
    _training_log(training_log, training_seed)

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
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--attempt", required=True)
    arguments = parser.parse_args(argv)
    manifest = prepare_evaluation_manifest(
        arguments.run_dir, project_root=arguments.project_root, attempt=arguments.attempt
    )
    print(json.dumps({"manifest_path": str(manifest), "manifest_sha256": sha256_file(manifest)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "prepare_evaluation_manifest"]
