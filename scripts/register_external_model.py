#!/usr/bin/env python3
"""Make an externally served model selectable in Nativ.

Nativ lists a model only when it has a Hugging Face cache style folder under
``~/.cache/huggingface/hub``: ``models--<org>--<name>/refs/main`` and a snapshot
folder holding the model's files. It also decides whether the model does text,
tools and reasoning from the top-level ``model_type`` in ``config.json``,
checked against the bundled runtime's ``model-capabilities.json``. For a model
served by an external engine that check is wrong: the bundled runtime never
loads the model. This tool creates the cache folder the app expects and, when
the real type is unknown to the bundled runtime, presents the model under a
text-generation type with ``--present-as``. It also writes the model's entry in
``remote-engines.json``.

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
from typing import Any


REVISION = "0123456789abcdef0123456789abcdef01234567"
DEFAULT_HUB_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
DEFAULT_ENGINES_FILE = (
    Path.home() / "Library" / "Application Support" / "Nativ" / "remote-engines.json"
)
DEFAULT_MANIFEST_FILE = Path(
    "/Applications/Nativ.app/Contents/Frameworks/NativServerKit.framework"
    "/Versions/A/Resources/mlx-vlm-server/model-capabilities.json"
)

HUB_FOLDER_PREFIX = "models--"
SNAPSHOTS_DIRECTORY = "snapshots"
REFS_DIRECTORY = "refs"
REF_MAIN_FILE = "main"
CONFIG_FILE = "config.json"
FETCH_LOG_FILE = "fetch.log"
DOWNLOAD_MARKER_SUFFIX = ".ok"
MODEL_TYPE_FIELD = "model_type"
BACKUP_TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"
TEMP_LABEL = ".register-external-model-"


class RegistrationError(Exception):
    """A refusal that leaves everything unchanged."""


@dataclass(frozen=True)
class LanguageRules:
    """The language capability of ``model-capabilities.json``."""

    model_types: frozenset[str]
    aliases: Mapping[str, str]
    generation_model_types: frozenset[str] | None


def normalize_model_type(model_type: str) -> str | None:
    """Mirror the registry: trim, lowercase, and treat empty as absent."""
    normalized = model_type.strip().lower()
    return normalized or None


def loader_for(model_type: str, rules: LanguageRules) -> str | None:
    """Return the bundled loader name for a type, as the app does."""
    normalized = normalize_model_type(model_type)
    if normalized is None:
        return None
    if normalized in rules.model_types:
        return normalized
    return rules.aliases.get(normalized)


def supports_text_generation(model_type: str, rules: LanguageRules) -> bool:
    """Return whether the app would class the type as text generation."""
    loader = loader_for(model_type, rules)
    if loader is None or rules.generation_model_types is None:
        return False
    return loader in rules.generation_model_types


def hub_folder(hub_cache: Path, model_id: str) -> Path:
    """Map a model id such as ``local/Foo-Bar`` to its cache folder."""
    return hub_cache / f"{HUB_FOLDER_PREFIX}{model_id.replace('/', '--')}"


def _read_json(path: Path, description: str) -> Any:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as error:
        raise RegistrationError(f"{description} not found: {path}") from error
    except OSError as error:
        raise RegistrationError(f"cannot read {description} {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise RegistrationError(f"{description} is not valid JSON: {path}: {error}") from error


def load_language_rules(manifest_path: Path) -> LanguageRules:
    """Read the language capability used by the app's model type check."""
    manifest = _read_json(manifest_path, "capability manifest")
    capabilities = manifest.get("capabilities") if isinstance(manifest, dict) else None
    language = capabilities.get("language") if isinstance(capabilities, dict) else None
    if not isinstance(language, dict):
        raise RegistrationError(
            f"capability manifest has no language capability: {manifest_path}"
        )

    model_types = language.get("model_types")
    if not isinstance(model_types, list) or not all(isinstance(item, str) for item in model_types):
        raise RegistrationError(f"capability manifest has invalid language model_types: {manifest_path}")

    aliases = language.get("aliases", {})
    if not isinstance(aliases, dict) or not all(
        isinstance(alias, str) and isinstance(loader, str) for alias, loader in aliases.items()
    ):
        raise RegistrationError(f"capability manifest has invalid language aliases: {manifest_path}")

    generation_types = language.get("generation_model_types")
    if generation_types is not None and (
        not isinstance(generation_types, list)
        or not all(isinstance(item, str) for item in generation_types)
    ):
        raise RegistrationError(
            f"capability manifest has invalid language generation_model_types: {manifest_path}"
        )

    return LanguageRules(
        model_types=frozenset(model_types),
        aliases=dict(aliases),
        generation_model_types=(
            frozenset(generation_types) if generation_types is not None else None
        ),
    )


def load_model_config(model_dir: Path) -> dict[str, Any]:
    """Read the model's top-level ``config.json``."""
    if not model_dir.is_dir():
        raise RegistrationError(f"model folder not found: {model_dir}")
    config = _read_json(model_dir / CONFIG_FILE, "model config")
    if not isinstance(config, dict):
        raise RegistrationError(f"model config is not a JSON object: {model_dir / CONFIG_FILE}")
    return config


def model_type_of(config: Mapping[str, Any]) -> str:
    model_type = config.get(MODEL_TYPE_FIELD)
    if not isinstance(model_type, str) or not normalize_model_type(model_type):
        raise RegistrationError(f"model config has no usable {MODEL_TYPE_FIELD} (found {model_type!r})")
    return model_type


def load_engines(path: Path) -> tuple[dict[str, Any], bool]:
    """Return the engines object and whether the file existed."""
    if not path.exists():
        return {}, False
    engines = _read_json(path, "engines file")
    if not isinstance(engines, dict):
        raise RegistrationError(f"engines file is not a JSON object: {path}")
    return engines, True


def _path_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _discard(path: Path) -> None:
    """Remove a file, a symlink (never following it), or a folder tree."""
    if path.is_symlink() or not path.is_dir():
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    for entry in os.scandir(path):
        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
            os.unlink(entry.path)
        else:
            _discard(Path(entry.path))
    os.rmdir(path)


def _temporary_path(folder: Path, label: str) -> Path:
    while True:
        candidate = folder / f"{TEMP_LABEL}{label}{secrets.token_hex(6)}"
        if not _path_exists(candidate):
            return candidate


def _build_linked_snapshot(target: Path, model_dir: Path, config: Mapping[str, Any], present_as: str) -> None:
    """Fill a snapshot folder with links to the model's files and a rewritten config."""
    target.mkdir()
    for entry in sorted(model_dir.iterdir()):
        name = entry.name
        if name == CONFIG_FILE or name.endswith(DOWNLOAD_MARKER_SUFFIX) or name == FETCH_LOG_FILE:
            continue
        os.symlink(os.path.abspath(entry), target / name)
    presented = dict(config)
    presented[MODEL_TYPE_FIELD] = present_as
    (target / CONFIG_FILE).write_text(
        json.dumps(presented, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _install_snapshot(
    hub: Path,
    model_dir: Path,
    config: Mapping[str, Any],
    present_as: str | None,
) -> Path:
    """Build the snapshot beside the old one and swap it in."""
    snapshots = hub / SNAPSHOTS_DIRECTORY
    snapshots.mkdir(parents=True, exist_ok=True)
    final = snapshots / REVISION
    temporary = _temporary_path(snapshots, "new-")

    def build(target: Path) -> None:
        if present_as is None:
            os.symlink(os.path.abspath(model_dir), target)
        else:
            _build_linked_snapshot(target, model_dir, config, present_as)

    try:
        build(temporary)
    except BaseException:
        _discard(temporary)
        raise

    backup = None
    if _path_exists(final):
        backup = _temporary_path(snapshots, "old-")
        os.rename(final, backup)
    try:
        os.rename(temporary, final)
    except OSError:
        if backup is not None and _path_exists(backup):
            os.rename(backup, final)
        _discard(temporary)
        raise
    if backup is not None:
        _discard(backup)
    return final


def _write_engines(path: Path, engines: Mapping[str, Any], existed: bool) -> Path | None:
    """Back up an existing engines file and replace it atomically."""
    backup = None
    if existed:
        backup = Path(f"{path}.bak-{datetime.now().strftime(BACKUP_TIMESTAMP_FORMAT)}")
        shutil.copy2(path, backup)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(engines, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return backup


def _engine_entry(args: argparse.Namespace) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "base_url": args.base_url,
        "model": args.served_model or args.id,
    }
    if args.api_key is not None:
        entry["api_key"] = args.api_key
    return entry


def _engines_with_entry(engines: Mapping[str, Any], model_id: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    """Add a new entry first, or update an existing one where it is."""
    if model_id in engines:
        updated = dict(engines)
        updated[model_id] = dict(entry)
        return updated
    return {model_id: dict(entry), **engines}


def _describe_engines_change(engines: Mapping[str, Any], model_id: str) -> str:
    return "update the existing entry" if model_id in engines else "add a new entry first"


def add_model(args: argparse.Namespace) -> int:
    if not args.id.strip():
        raise RegistrationError("model id must not be empty")
    model_dir = Path(args.model_dir)
    config = load_model_config(model_dir)
    model_type = model_type_of(config)
    rules = load_language_rules(Path(args.manifest))

    if supports_text_generation(model_type, rules):
        present_as = None
        snapshot_mode = f"a single link to {os.path.abspath(model_dir)}"
    else:
        if args.present_as is None:
            raise RegistrationError(
                f"model type {model_type!r} is unknown to the bundled runtime; "
                "pass --present-as with a text-generation type it knows"
            )
        if not supports_text_generation(args.present_as, rules):
            raise RegistrationError(
                f"--present-as type {args.present_as!r} is not a text-generation type "
                "the bundled runtime knows"
            )
        present_as = args.present_as
        snapshot_mode = "a folder of links with a rewritten config.json"

    hub = hub_folder(Path(args.hub_cache), args.id)
    hub_exists = _path_exists(hub)
    if hub_exists and not args.replace:
        raise RegistrationError(f"hub folder already exists: {hub}; pass --replace to rebuild it")

    engines_path = Path(args.engines)
    engines, engines_existed = load_engines(engines_path)
    entry = _engine_entry(args)

    print(f"Model id: {args.id}")
    print(f"Model type: {model_type}" + (f" (presented as {present_as})" if present_as else ""))
    print(f"Hub folder: {hub}")
    print(f"Snapshot: {snapshot_mode}")
    print(f"Engines file: {engines_path} ({_describe_engines_change(engines, args.id)})")
    if args.dry_run:
        print("Dry run: nothing changed.")
        return 0

    hub.mkdir(parents=True, exist_ok=True)
    snapshot = _install_snapshot(hub, model_dir, config, present_as)
    refs = hub / REFS_DIRECTORY
    refs.mkdir(exist_ok=True)
    (refs / REF_MAIN_FILE).write_text(REVISION + "\n", encoding="utf-8")
    print(f"Created snapshot: {snapshot}")
    print(f"Wrote revision to: {refs / REF_MAIN_FILE}")

    backup = _write_engines(
        engines_path, _engines_with_entry(engines, args.id, entry), engines_existed
    )
    if backup is not None:
        print(f"Backed up engines file to: {backup}")
    print(f"Updated engines file: {engines_path}")
    return 0


def remove_model(args: argparse.Namespace) -> int:
    if not args.id.strip():
        raise RegistrationError("model id must not be empty")
    hub = hub_folder(Path(args.hub_cache), args.id)
    engines_path = Path(args.engines)
    hub_exists = _path_exists(hub)
    engines, engines_existed = load_engines(engines_path)

    if hub_exists:
        ref_main = hub / REFS_DIRECTORY / REF_MAIN_FILE
        try:
            actual_revision = ref_main.read_text(encoding="utf-8").strip()
        except FileNotFoundError as error:
            raise RegistrationError(
                f"hub folder was not made by this tool (no {ref_main}): {hub}"
            ) from error
        except (OSError, UnicodeDecodeError) as error:
            raise RegistrationError(f"cannot read {ref_main}: {error}") from error
        if actual_revision != REVISION:
            raise RegistrationError(
                f"hub folder was not made by this tool (refs/main holds "
                f"{actual_revision!r}, expected {REVISION}): {hub}"
            )

    entry_present = engines_existed and args.id in engines
    print(f"Model id: {args.id}")
    print(f"Hub folder: {hub}" + ("" if hub_exists else " (missing; skipped)"))
    print(
        f"Engines file: {engines_path}"
        + ("" if engines_existed else " (missing; skipped)")
        + ("" if not engines_existed or entry_present else " (entry missing; skipped)")
    )
    if args.dry_run:
        print("Dry run: nothing changed.")
        return 0

    if hub_exists:
        _discard(hub)
        print(f"Removed hub folder: {hub}")
    if engines_existed and entry_present:
        remaining = {key: value for key, value in engines.items() if key != args.id}
        backup = _write_engines(engines_path, remaining, True)
        if backup is not None:
            print(f"Backed up engines file to: {backup}")
        print(f"Removed engines entry: {args.id}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Register an externally served model with Nativ."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    add = subcommands.add_parser(
        "add", help="create the model's cache folder and engines entry"
    )
    add.add_argument("--id", required=True, help="model id, such as local/Example-Model")
    add.add_argument("--model-dir", required=True, help="folder holding the model's files")
    add.add_argument("--base-url", required=True, help="the engine's OpenAI-compatible base URL")
    add.add_argument("--served-model", help="name the engine serves, if not the model id")
    add.add_argument("--api-key", help="API key sent to the engine")
    add.add_argument(
        "--present-as",
        help="text-generation model type to present an unknown type as",
    )
    add.add_argument("--replace", action="store_true", help="rebuild an existing hub folder")
    add.add_argument("--dry-run", action="store_true", help="print the plan and change nothing")
    add.add_argument("--hub-cache", type=Path, default=DEFAULT_HUB_CACHE, help="Hugging Face hub cache")
    add.add_argument("--engines", type=Path, default=DEFAULT_ENGINES_FILE, help="engines file")
    add.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_FILE, help="capability manifest")

    remove = subcommands.add_parser(
        "remove", help="remove the model's cache folder and engines entry"
    )
    remove.add_argument("--id", required=True, help="model id")
    remove.add_argument("--dry-run", action="store_true", help="print the plan and change nothing")
    remove.add_argument("--hub-cache", type=Path, default=DEFAULT_HUB_CACHE, help="Hugging Face hub cache")
    remove.add_argument("--engines", type=Path, default=DEFAULT_ENGINES_FILE, help="engines file")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    action: Callable[[argparse.Namespace], int] = (
        add_model if args.command == "add" else remove_model
    )
    try:
        return action(args)
    except RegistrationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
