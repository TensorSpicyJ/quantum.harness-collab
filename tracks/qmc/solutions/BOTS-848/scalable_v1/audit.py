from __future__ import annotations

import ast
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .protocol import ProtocolConfig


@dataclass(frozen=True)
class AuditResult:
    valid: bool
    issues: tuple[str, ...]
    manifest_sha256: str
    artifact_bytes: int = 0
    artifact_paths: Mapping[str, Path] | None = None
    source_files: Mapping[str, tuple[Path, str]] | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def imported_modules(source: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            found.add(module)
            found.update(f"{module}.{alias.name}" for alias in node.names)
    return found


def freeze_manifest(
    *,
    run_dir: Path,
    project_root: Path,
    route: str,
    attempt: str,
    protocol: ProtocolConfig,
    selected_update: int,
    training_seed: int,
    source_files: list[Path],
    artifact_files: dict[str, Path],
    auxiliary_files: dict[str, Path] | None = None,
) -> Path:
    run_dir = Path(run_dir).resolve()
    project_root = Path(project_root).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    expected_roles = {"checkpoint", "optimizer_state", "training_log"}
    if set(artifact_files) != expected_roles:
        raise ValueError("artifact roles must be checkpoint, optimizer_state, training_log")
    auxiliaries = {} if auxiliary_files is None else dict(auxiliary_files)
    if set(auxiliaries) & expected_roles or any(
        not isinstance(role, str) or not role for role in auxiliaries
    ):
        raise ValueError("auxiliary artifact roles must be nonempty and distinct")

    sources = []
    for source_file in source_files:
        source_path = Path(source_file).resolve()
        sources.append(
            {
                "path": source_path.relative_to(project_root).as_posix(),
                "sha256": sha256_file(source_path),
            }
        )

    artifacts = []
    for role, artifact_file in artifact_files.items():
        artifact_path = Path(artifact_file).resolve()
        artifacts.append(
            {
                "role": role,
                "path": artifact_path.relative_to(run_dir).as_posix(),
                "sha256": sha256_file(artifact_path),
            }
        )

    auxiliary_artifacts = []
    for role, auxiliary_file in auxiliaries.items():
        auxiliary_path = Path(auxiliary_file).resolve()
        auxiliary_artifacts.append(
            {
                "role": role,
                "path": auxiliary_path.relative_to(run_dir).as_posix(),
                "sha256": sha256_file(auxiliary_path),
            }
        )

    payload = {
        "schema_version": "challenge-15-frozen-manifest-v1",
        "route": route,
        "attempt": attempt,
        "protocol_sha256": protocol.sha256,
        "training_seed": training_seed,
        "selected_capacity": dict(protocol.capacity["routes"][route]),
        "selected_update": selected_update,
        "checkpoint_policy": "final_update",
        "human_blind": False,
        "oracle_accesses": [],
        "source_files": sources,
        "artifacts": artifacts,
    }
    if auxiliary_artifacts:
        payload["auxiliary_artifacts"] = auxiliary_artifacts
    manifest_path = run_dir / "training-manifest.json"
    serialized = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=run_dir,
        prefix=f".{manifest_path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        handle = os.fdopen(descriptor, "w", encoding="utf-8", newline="\n")
        descriptor = -1
        with handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, manifest_path)
    finally:
        if descriptor != -1:
            os.close(descriptor)
        temporary_path.unlink(missing_ok=True)
    return manifest_path


def verify_manifest(
    manifest_path: Path,
    *,
    project_root: Path,
    protocol: ProtocolConfig,
    expected_training_seed: int | None = None,
) -> AuditResult:
    manifest_path = Path(manifest_path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    issues: list[str] = []

    if payload.get("schema_version") != "challenge-15-frozen-manifest-v1":
        issues.append("manifest schema mismatch")
    if payload.get("protocol_sha256") != protocol.sha256:
        issues.append("protocol hash mismatch")

    route = payload.get("route")
    routes = protocol.capacity["routes"]
    if route not in routes:
        issues.append("route not frozen by protocol")
    elif payload.get("selected_capacity") != dict(routes[route]):
        issues.append("selected capacity mismatch")

    if payload.get("selected_update") != protocol.training["optimizer_updates"]:
        issues.append("selected update mismatch")
    training_seed = payload.get("training_seed")
    if training_seed not in protocol.training["seeds"]:
        issues.append("training seed not frozen by protocol")
    if expected_training_seed is not None and training_seed != expected_training_seed:
        issues.append("training seed mismatch")
    if payload.get("checkpoint_policy") != "final_update":
        issues.append("checkpoint policy mismatch")
    if payload.get("human_blind") is not False:
        issues.append("human_blind must be false")
    if payload.get("oracle_accesses") != []:
        issues.append("oracle accesses must be empty")

    source_items = payload.get("source_files", [])
    if not source_items:
        issues.append("source files must be nonempty")
    forbidden_prefixes = protocol.oracle["forbidden_module_prefixes"]
    forbidden_fragments = protocol.oracle["forbidden_path_fragments"]
    root = Path(project_root).resolve()
    verified_sources: dict[str, tuple[Path, str]] = {}
    seen_source_paths: set[str] = set()
    for item in source_items:
        relative = item.get("path") if isinstance(item, dict) else None
        digest = item.get("sha256") if isinstance(item, dict) else None
        if not isinstance(relative, str) or relative in seen_source_paths:
            issues.append("source path must be a unique string")
            continue
        seen_source_paths.add(relative)
        source_path = (root / relative).resolve()
        if (
            root not in source_path.parents
            or not source_path.is_file()
            or sha256_file(source_path) != digest
        ):
            issues.append(f"source hash mismatch or path escape: {source_path}")
            continue
        verified_sources[relative] = (source_path, str(digest))
        source = source_path.read_text(encoding="utf-8")
        for module in sorted(imported_modules(source)):
            if any(
                module == prefix or module.startswith(f"{prefix}.")
                for prefix in forbidden_prefixes
            ):
                issues.append(f"forbidden candidate import: {module}")
        for prefix in forbidden_prefixes:
            if prefix in source and not any(prefix in issue for issue in issues):
                issues.append(f"forbidden candidate module reference: {prefix}")
        for fragment in forbidden_fragments:
            if fragment in source:
                issues.append(f"forbidden oracle path fragment: {fragment}")

    artifact_items = payload.get("artifacts", [])
    artifact_roles = [item.get("role") for item in artifact_items]
    expected_roles = {"checkpoint", "optimizer_state", "training_log"}
    if set(artifact_roles) != expected_roles or len(artifact_roles) != len(expected_roles):
        issues.append("artifact roles mismatch")
    artifact_bytes = 0
    artifact_paths: dict[str, Path] = {}
    run_root = manifest_path.parent.resolve()
    for item in artifact_items:
        role = item.get("role")
        artifact_path = (run_root / item["path"]).resolve()
        if (
            run_root not in artifact_path.parents
            or not artifact_path.is_file()
            or sha256_file(artifact_path) != item.get("sha256")
        ):
            issues.append(
                f"artifact hash mismatch or path escape ({role}): {artifact_path}"
            )
            continue
        artifact_bytes += artifact_path.stat().st_size
        if isinstance(role, str):
            artifact_paths[role] = artifact_path

    auxiliary_items = payload.get("auxiliary_artifacts", [])
    if not isinstance(auxiliary_items, list):
        issues.append("auxiliary artifacts must be a list")
        auxiliary_items = []
    auxiliary_roles: set[str] = set()
    for item in auxiliary_items:
        if not isinstance(item, dict):
            issues.append("auxiliary artifact entry must be an object")
            continue
        role = item.get("role")
        relative = item.get("path")
        if (
            not isinstance(role, str)
            or not role
            or role in auxiliary_roles
            or role in expected_roles
            or not isinstance(relative, str)
        ):
            issues.append("auxiliary artifact roles/paths are invalid")
            continue
        auxiliary_roles.add(role)
        auxiliary_path = (run_root / relative).resolve()
        if (
            run_root not in auxiliary_path.parents
            or not auxiliary_path.is_file()
            or sha256_file(auxiliary_path) != item.get("sha256")
        ):
            issues.append(
                f"auxiliary artifact hash mismatch or path escape ({role}): "
                f"{auxiliary_path}"
            )
            continue
        artifact_bytes += auxiliary_path.stat().st_size
        artifact_paths[role] = auxiliary_path

    return AuditResult(
        valid=not issues,
        issues=tuple(issues),
        manifest_sha256=sha256_file(manifest_path),
        artifact_bytes=artifact_bytes,
        artifact_paths=artifact_paths,
        source_files=verified_sources,
    )
