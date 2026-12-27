# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Platform manifest generation engine."""

from pathlib import Path
from typing import Any, Optional

from solstone_platform.canonical import canonical_json_bytes, parse_json_strict
from solstone_platform.ingest import (
    IngestedComponent,
    ingest_desktop,
    ingest_journal,
    ingest_tmux,
)
from solstone_platform.pins import MinisignPin, PinSet, embedded_pins
from solstone_platform.publish import validate_produced_catalogue
from solstone_platform.refusals import (
    RELEASE_COHERENCE,
    SCHEMA_INVALID,
    VERSION_INVALID,
    Refusal,
)
from solstone_platform.schema import (
    TMUX_RETIREMENT_FLOOR,
    is_valid_catalogue_revision,
    is_valid_semver,
    validate_platform_manifest,
)


def load_minimum_installer_revision(repo_root: Path) -> int:
    compat_path = repo_root / "compat" / "minimum_installer_revision"
    if not compat_path.is_file():
        raise Refusal(SCHEMA_INVALID, "compat/minimum_installer_revision file not found")
    content = compat_path.read_text(encoding="utf-8").strip()
    try:
        rev = int(content)
        if rev < 1:
            raise ValueError()
        return rev
    except ValueError as err:
        raise Refusal(SCHEMA_INVALID, f"invalid minimum_installer_revision: '{content}'") from err


def load_handler_contract(repo_root: Path, comp_name: str) -> dict[str, Any]:
    contract_path = repo_root / "contracts" / f"{comp_name}.v1.json"
    if not contract_path.is_file():
        raise Refusal(SCHEMA_INVALID, f"handler contract not found: {contract_path}")
    data = parse_json_strict(contract_path.read_bytes())
    if not isinstance(data, dict):
        raise Refusal(SCHEMA_INVALID, f"invalid contract format for {comp_name}")
    return data


def build_component_manifest(
    ingested: IngestedComponent,
    contract: dict[str, Any],
) -> dict[str, Any]:
    comp_obj: dict[str, Any] = {
        "version": ingested.version,
        "handler_contract_version": contract["contract_version"],
        "install_entrypoint": contract["install_entrypoint"],
        "uninstall_service_entrypoint": contract["uninstall_service_entrypoint"],
    }
    if ingested.provenance is not None:
        comp_obj["provenance"] = ingested.provenance

    comp_obj["arches"] = ingested.arches
    return comp_obj


def generate_platform_manifest(
    version: Optional[str],
    lane: str,
    created_unix: int,
    source_commit: str,
    platform_key_id: str,
    repo_root: Path,
    journal_dir: Path,
    desktop_dir: Path,
    tmux_dir: Optional[Path] = None,
    journal_origin: str = "https://updates.solstone.app",
    bootstrap_file: Optional[Path] = None,
    pins: Optional[PinSet] = None,
    catalogue_revision: Optional[int] = None,
    minimum_installer_revision: Optional[int] = None,
    installer: Optional[dict[str, Any]] = None,
) -> bytes:
    """Generate a canonical, validated platform.json manifest."""
    if repo_root is None or journal_dir is None or desktop_dir is None:
        raise Refusal(SCHEMA_INVALID, "missing required directories for manifest generation")

    if catalogue_revision is None:
        # Schema 1 mode
        if version is None or not is_valid_semver(version):
            raise Refusal(VERSION_INVALID, f"invalid platform version: '{version}'")
    else:
        # Schema 2 mode
        if version is not None:
            raise Refusal(SCHEMA_INVALID, "version must not be specified when catalogue_revision is set")
        if not is_valid_catalogue_revision(catalogue_revision):
            raise Refusal(SCHEMA_INVALID, f"invalid catalogue_revision: {catalogue_revision}")

    if pins is None:
        pins = embedded_pins()

    if minimum_installer_revision is not None:
        min_installer_rev = minimum_installer_revision
    else:
        min_installer_rev = load_minimum_installer_revision(repo_root)

    include_tmux = min_installer_rev < TMUX_RETIREMENT_FLOOR

    if include_tmux and tmux_dir is None:
        raise Refusal(SCHEMA_INVALID, "tmux_dir is required for catalogues below the retirement floor")

    # Ingest components
    journal_comp = ingest_journal(
        native_dir=journal_dir,
        lane=lane,
        origin=journal_origin,
        bootstrap_file=bootstrap_file,
        pin=pins.journal,
    )
    desktop_comp = ingest_desktop(
        native_dir=desktop_dir,
        pin=pins.desktop,
    )

    return _assemble_manifest(
        journal_comp, desktop_comp, repo_root=repo_root, version=version,
        catalogue_revision=catalogue_revision, lane=lane, created_unix=created_unix,
        source_commit=source_commit, platform_key_id=platform_key_id,
        min_installer_rev=min_installer_rev, installer=installer,
        tmux=(tmux_dir, pins.tmux) if include_tmux and tmux_dir is not None else None,
    )


def _assemble_manifest(
    journal_comp: IngestedComponent,
    desktop_comp: IngestedComponent,
    *,
    repo_root: Path,
    version: Optional[str],
    catalogue_revision: Optional[int],
    lane: str,
    created_unix: int,
    source_commit: str,
    platform_key_id: str,
    min_installer_rev: int,
    installer: Optional[dict[str, Any]],
    tmux: Optional[tuple[Path, MinisignPin]] = None,
) -> bytes:
    """Build and validate the catalogue from verified journal and desktop inputs."""
    journal_contract = load_handler_contract(repo_root, "journal")
    desktop_contract = load_handler_contract(repo_root, "desktop")

    components = {
        "journal": build_component_manifest(journal_comp, journal_contract),
        "desktop": build_component_manifest(desktop_comp, desktop_contract),
    }

    if tmux is not None:
        tmux_dir, tmux_pin = tmux
        tmux_comp = ingest_tmux(native_dir=tmux_dir, pin=tmux_pin)
        tmux_contract = load_handler_contract(repo_root, "tmux")
        components["tmux"] = build_component_manifest(tmux_comp, tmux_contract)

    manifest = {
        "schema_version": 1 if catalogue_revision is None else 2,
        "protocol_version": 1,
        "version": version if catalogue_revision is None else journal_comp.version,
        "lane": lane,
        "created_unix": created_unix,
        "platform_key_id": platform_key_id,
        "minimum_installer_revision": min_installer_rev,
        "source_commit": source_commit,
        "components": components,
    }

    if catalogue_revision is not None:
        manifest["catalogue_revision"] = catalogue_revision
    if installer is not None:
        if catalogue_revision is None:
            raise Refusal(SCHEMA_INVALID, "only a schema 2 catalogue names its installer")
        manifest["installer"] = dict(installer)

    # Validate against full schema rules
    validate_platform_manifest(manifest)
    validate_produced_catalogue(
        manifest,
        desktop_minimum_path=repo_root / "compat" / "terminal_capture_desktop_minimum",
    )

    # Serialize to RFC 8785 canonical bytes
    return canonical_json_bytes(manifest)
