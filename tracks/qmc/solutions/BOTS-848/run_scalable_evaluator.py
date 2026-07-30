from __future__ import annotations

import argparse
import ast
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import importlib.abc
from pathlib import Path
import sys
import sysconfig
from typing import Any

from scalable_v1.audit import sha256_file, verify_manifest
from scalable_v1.evaluator import evaluate_candidate, write_json_report
from scalable_v1.protocol import ProtocolConfig, load_protocol


CandidateFactory = Callable[..., tuple[Any, Any]]


@dataclass(frozen=True)
class VerifiedFactoryImport:
    import_root: Path
    project_root: Path
    allowed_sources: dict[Path, str]


def _local_module_source(import_root: Path, module_name: str) -> Path | None:
    parts = module_name.split(".")
    module_file = import_root.joinpath(*parts).with_suffix(".py")
    package_file = import_root.joinpath(*parts, "__init__.py")
    matches = [path.resolve() for path in (module_file, package_file) if path.is_file()]
    if len(matches) > 1:
        raise ValueError(f"ambiguous local import dependency: {module_name}")
    return matches[0] if matches else None


def _module_name_for_path(import_root: Path, source_path: Path) -> tuple[str, bool]:
    relative = source_path.relative_to(import_root)
    if relative.name == "__init__.py":
        return ".".join(relative.parts[:-1]), True
    return ".".join((*relative.parts[:-1], relative.stem)), False


def _imported_local_names(
    source_path: Path, *, module_name: str, is_package: bool, import_root: Path
) -> set[str]:
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError) as error:
        raise ValueError(f"cannot parse verified factory dependency: {source_path}") from error
    package_parts = module_name.split(".") if is_package else module_name.split(".")[:-1]
    found: set[str] = set()
    for node in ast.walk(tree):
        candidates: list[str] = []
        if isinstance(node, ast.Import):
            candidates.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                remove = node.level - 1
                if remove > len(package_parts):
                    raise ValueError("relative import escapes verified package")
                prefix = package_parts[: len(package_parts) - remove]
                base_parts = [*prefix, *((node.module or "").split("."))]
            else:
                base_parts = (node.module or "").split(".")
            base_parts = [part for part in base_parts if part]
            if base_parts:
                candidates.append(".".join(base_parts))
                candidates.extend(
                    ".".join((*base_parts, alias.name)) for alias in node.names
                )
        for candidate in candidates:
            if candidate and _local_module_source(import_root, candidate) is not None:
                found.add(candidate)
    return found


class _VerifiedOriginImportGuard(importlib.abc.MetaPathFinder):
    def __init__(
        self,
        *,
        finders: tuple[object, ...],
        allowed_sources: dict[Path, str],
        trusted_roots: tuple[Path, ...],
    ) -> None:
        self._finders = finders
        self._allowed_sources = allowed_sources
        self._trusted_roots = trusted_roots

    def _validate_origin(self, fullname: str, origin: object) -> None:
        if origin is None or origin in {"built-in", "frozen"}:
            return
        if not isinstance(origin, str):
            raise ImportError(f"resolved import origin is invalid: {fullname}")
        origin_path = Path(origin).resolve()
        expected = self._allowed_sources.get(origin_path)
        if expected is not None:
            if not origin_path.is_file() or sha256_file(origin_path) != expected:
                raise ImportError(
                    f"resolved import origin hash differs from verified manifest: {fullname}"
                )
            return
        if any(
            origin_path == root or root in origin_path.parents
            for root in self._trusted_roots
        ):
            return
        raise ImportError(
            f"resolved import origin is not bound by verified manifest: "
            f"{fullname} ({origin_path})"
        )

    def find_spec(self, fullname, path=None, target=None):
        for finder in self._finders:
            method = getattr(finder, "find_spec", None)
            if method is None:
                continue
            spec = method(fullname, path, target)
            if spec is not None:
                self._validate_origin(fullname, getattr(spec, "origin", None))
                return spec
        return None


@contextmanager
def verified_import_environment(binding: VerifiedFactoryImport):
    original_path = list(sys.path)
    original_meta_path = list(sys.meta_path)
    root = binding.import_root.resolve()
    project_root = binding.project_root.resolve()
    retained = []
    for entry in original_path:
        try:
            resolved = Path(entry or ".").resolve()
        except OSError:
            retained.append(entry)
            continue
        project_related = (
            resolved == project_root
            or project_root in resolved.parents
            or resolved in project_root.parents
        )
        if not project_related:
            retained.append(entry)
    trusted_roots = {
        Path(sys.base_prefix).resolve(),
        Path(sys.prefix).resolve(),
        *(
            Path(value).resolve()
            for value in sysconfig.get_paths().values()
            if isinstance(value, str) and value
        ),
    }
    guard = _VerifiedOriginImportGuard(
        finders=tuple(original_meta_path),
        allowed_sources=binding.allowed_sources,
        trusted_roots=tuple(sorted(trusted_roots, key=str)),
    )
    sys.path[:] = [str(root), *retained]
    sys.meta_path[:] = [guard]
    try:
        yield
    finally:
        sys.meta_path[:] = original_meta_path
        sys.path[:] = original_path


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
) -> VerifiedFactoryImport:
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

    required: dict[str, Path] = {}

    def require_local(local_name: str, local_path: Path) -> None:
        required[local_name] = local_path.resolve()
        local_parts = local_name.split(".")
        for depth in range(1, len(local_parts)):
            package_name = ".".join(local_parts[:depth])
            initializer = import_root.joinpath(*local_parts[:depth], "__init__.py")
            if initializer.is_file():
                required[package_name] = initializer.resolve()

    require_local(module_name, module_path)

    if module_name in sys.modules:
        raise ValueError("factory module must not be loaded before source verification")

    checked: set[str] = set()
    while True:
        pending = [(name, path) for name, path in required.items() if name not in checked]
        if not pending:
            break
        package_name, required_path = pending[0]
        relative = required_path.relative_to(root).as_posix()
        binding = verified_sources.get(relative)
        if (
            binding is None
            or binding[0].resolve() != required_path
            or sha256_file(required_path) != binding[1]
        ):
            kind = "factory source or parent package" if package_name == module_name or package_name in module_name else "local import dependency"
            raise ValueError(f"{kind} is not bound by verified manifest: {relative}")
        loaded = sys.modules.get(package_name)
        if loaded is not None:
            loaded_file = getattr(loaded, "__file__", None)
            if loaded_file is None or Path(loaded_file).resolve() != required_path:
                raise ValueError("loaded factory module does not match verified manifest")
        checked.add(package_name)
        dependency_name, dependency_is_package = _module_name_for_path(
            import_root, required_path
        )
        for imported_name in _imported_local_names(
            required_path,
            module_name=dependency_name,
            is_package=dependency_is_package,
            import_root=import_root,
        ):
            imported_path = _local_module_source(import_root, imported_name)
            assert imported_path is not None
            require_local(imported_name, imported_path)

    allowed_sources = {
        path.resolve(): digest for _, (path, digest) in verified_sources.items()
    }
    return VerifiedFactoryImport(
        import_root=import_root,
        project_root=root,
        allowed_sources=allowed_sources,
    )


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
    import_binding = verified_factory_import_root(
        arguments.candidate,
        project_root=arguments.project_root,
        verified_sources=dict(audit.source_files),
    )
    with verified_import_environment(import_binding):
        factory = load_factory(arguments.candidate)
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
