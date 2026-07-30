from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import importlib
from pathlib import Path
import sys
from typing import Any

from scalable_v1.audit import sha256_file, verify_manifest
from scalable_v1.evaluator import evaluate_candidate, write_json_report
from scalable_v1.protocol import ProtocolConfig, load_protocol


CandidateFactory = Callable[..., tuple[Any, Any]]


def _factory_parts(specification: str) -> tuple[str, str]:
    module_name, separator, factory_name = specification.partition(":")
    if (
        separator != ":"
        or not module_name
        or not factory_name
        or ":" in factory_name
        or any(not part.isidentifier() for part in module_name.split("."))
        or not factory_name.isidentifier()
    ):
        raise ValueError("candidate factory must use module:factory")
    return module_name, factory_name


def load_factory(specification: str) -> CandidateFactory:
    module_name, factory_name = _factory_parts(specification)
    try:
        module = importlib.import_module(module_name)
        factory = getattr(module, factory_name)
    except (ImportError, AttributeError) as error:
        raise ValueError("candidate factory must use module:factory") from error
    if not callable(factory):
        raise ValueError("candidate factory must use module:factory")
    return factory


def verified_factory_import_root(
    specification: str,
    *,
    project_root: Path,
    verified_sources: dict[str, tuple[Path, str]],
) -> Path:
    """Resolve and bind factory code without importing or finding its spec."""

    module_name, _ = _factory_parts(specification)
    parts = module_name.split(".")
    file_suffix = "/".join(parts) + ".py"
    package_suffix = "/".join((*parts, "__init__.py"))
    matches = [
        (relative, path, digest, relative.endswith(package_suffix))
        for relative, (path, digest) in verified_sources.items()
        if relative == file_suffix
        or relative.endswith("/" + file_suffix)
        or relative == package_suffix
        or relative.endswith("/" + package_suffix)
    ]
    if len(matches) != 1:
        raise ValueError("factory source is not uniquely bound by verified manifest")
    _, module_path, _, is_package = matches[0]
    root = Path(project_root).resolve()
    module_path = module_path.resolve()
    module_directory = module_path.parent
    import_root = module_directory
    for _ in range(len(parts) - 1):
        import_root = import_root.parent
    if import_root != root and root not in import_root.parents:
        raise ValueError("factory import root escapes project root")

    required: dict[str, Path] = {module_name: module_path}
    for depth in range(1, len(parts)):
        package_name = ".".join(parts[:depth])
        initializer = import_root.joinpath(*parts[:depth], "__init__.py")
        if initializer.is_file():
            required[package_name] = initializer.resolve()
    if is_package:
        required[module_name] = module_path

    if module_name in sys.modules:
        raise ValueError("factory module must not be loaded before source verification")

    for package_name, required_path in required.items():
        relative = required_path.relative_to(root).as_posix()
        binding = verified_sources.get(relative)
        if (
            binding is None
            or binding[0].resolve() != required_path
            or sha256_file(required_path) != binding[1]
        ):
            raise ValueError(
                f"factory source or parent package is not bound by verified manifest: "
                f"{relative}"
            )
        loaded = sys.modules.get(package_name)
        if loaded is not None:
            loaded_file = getattr(loaded, "__file__", None)
            if loaded_file is None or Path(loaded_file).resolve() != required_path:
                raise ValueError("loaded factory module does not match verified manifest")
    return import_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the scalable-v1 evaluator")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--training-seed", required=True, type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    protocol = load_protocol()
    if arguments.training_seed not in protocol.training["seeds"]:
        parser.error("training seed must be one of the frozen protocol seeds")

    audit = verify_manifest(
        arguments.manifest,
        project_root=arguments.project_root,
        protocol=protocol,
        expected_training_seed=arguments.training_seed,
    )
    if not audit.valid or audit.artifact_paths is None or audit.source_files is None:
        raise ValueError(f"manifest audit failed before factory: {'; '.join(audit.issues)}")
    import_root = verified_factory_import_root(
        arguments.candidate,
        project_root=arguments.project_root,
        verified_sources=dict(audit.source_files),
    )
    sys.path.insert(0, str(import_root))
    try:
        factory = load_factory(arguments.candidate)
    finally:
        sys.path.pop(0)
    candidate, diagnostics = factory(
        protocol,
        arguments.training_seed,
        verified_artifacts=dict(audit.artifact_paths),
    )
    record = evaluate_candidate(
        candidate=candidate,
        diagnostics=diagnostics,
        protocol=protocol,
        manifest_path=arguments.manifest,
        project_root=arguments.project_root,
        oracle_path=arguments.oracle,
        training_seed=arguments.training_seed,
        progress=lambda message: print(message, flush=True),
    )
    write_json_report(record, arguments.output)
    return 0 if record["gates"]["scalable_v1_pass"] is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
