#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Build engine and pin substitution rail for the Solstone POSIX platform installer."""

import argparse
import hashlib
from pathlib import Path
import re
import sys

from solstone_platform.installer_strings import (
    ENGLISH_ONLY_CONTEXTS,
    apply_runtime_catalog,
    read_catalog,
    read_locale_catalog,
    render_installer_strings,
)
from solstone_platform.pins import (
    DESKTOP_KEY_ID,
    DESKTOP_PUBKEY,
    JOURNAL_KEY_ID,
    JOURNAL_PUBKEY,
    TMUX_KEY_ID,
    TMUX_PUBKEY,
    PinSet,
    load_pin_file,
    parse_minisign_pub,
)
from solstone_platform.refusals import PIN_MISMATCH, PRODUCTION_UNAVAILABLE, Refusal

DEFAULT_ORIGIN = "https://updates.solstone.app"
LOOPBACK_ORIGIN_RE = re.compile(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})", re.ASCII)
KEY_ID_RE = re.compile(r"[0-9A-Fa-f]{16}", re.ASCII)


def validate_origin(origin: str) -> str:
    if origin == DEFAULT_ORIGIN:
        return origin
    match = LOOPBACK_ORIGIN_RE.fullmatch(origin)
    if match is None or int(match.group(1)) > 65535:
        raise Refusal("origin-invalid", f"unsupported installer origin: {origin}")
    return origin


def load_revisions(repo_root: Path) -> tuple[int, int]:
    inst_rev_path = repo_root / "compat" / "installer_revision"
    min_rev_path = repo_root / "compat" / "minimum_installer_revision"

    if not inst_rev_path.is_file():
        raise Refusal("compat-missing", f"missing {inst_rev_path}")
    if not min_rev_path.is_file():
        raise Refusal("compat-missing", f"missing {min_rev_path}")

    try:
        inst_rev = int(inst_rev_path.read_text(encoding="utf-8").strip())
        min_rev = int(min_rev_path.read_text(encoding="utf-8").strip())
        return inst_rev, min_rev
    except ValueError as err:
        raise Refusal("compat-invalid", f"invalid revision number: {err}") from err


def verify_native_pins(repo_root: Path) -> dict[str, tuple[str, str]]:
    pins_dir = repo_root / "pins"
    j_pin = load_pin_file(pins_dir / "journal.pub")
    d_pin = load_pin_file(pins_dir / "desktop.pub")
    t_pin = load_pin_file(pins_dir / "tmux.pub")

    if j_pin.key_id != JOURNAL_KEY_ID or j_pin.pubkey != JOURNAL_PUBKEY:
        raise Refusal(PIN_MISMATCH, "journal.pub does not match pins.py constants bit-identically")
    if d_pin.key_id != DESKTOP_KEY_ID or d_pin.pubkey != DESKTOP_PUBKEY:
        raise Refusal(PIN_MISMATCH, "desktop.pub does not match pins.py constants bit-identically")
    if t_pin.key_id != TMUX_KEY_ID or t_pin.pubkey != TMUX_PUBKEY:
        raise Refusal(PIN_MISMATCH, "tmux.pub does not match pins.py constants bit-identically")

    return {
        "journal": (j_pin.key_id, j_pin.pubkey),
        "desktop": (d_pin.key_id, d_pin.pubkey),
        "tmux": (t_pin.key_id, t_pin.pubkey),
    }


def embedded_runtime(repo_root: Path, *, is_production: bool = False) -> str:
    """Stage the exact reviewed runtime; never execute helpers from caller cwd."""
    paths = [
        "helpers/solstone-pkg-helper.sh",
        "handlers/desktop/v1/install-desktop",
        "handlers/desktop/v1/uninstall-desktop-service",
        "handlers/tmux/v1/install-tmux",
        "handlers/tmux/v1/uninstall-tmux-service",
    ]
    lines = ["init_bundled_runtime() {", '    BUNDLED_RUNTIME="${SCRATCH_DIR}/runtime"']
    pkg_helper_sha256 = ""
    for index, relative in enumerate(paths):
        content = (repo_root / relative).read_text(encoding="utf-8")
        if relative == "helpers/solstone-pkg-helper.sh":
            if is_production:
                marker = "\nALLOW_TEST_FLAGS=1\n"
                if content.count(marker) != 1:
                    raise Refusal("runtime-invalid", f"missing ALLOW_TEST_FLAGS=1 marker in {relative}")
                content = content.replace(marker, "\nALLOW_TEST_FLAGS=0\n", 1)
            pkg_helper_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        delimiter = f"SOLSTONE_RUNTIME_FILE_{index}_END"
        if delimiter in content.splitlines() or not content.endswith("\n"):
            raise Refusal("runtime-invalid", f"invalid embedding boundary: {relative}")
        target = f'"$BUNDLED_RUNTIME/{relative}"'
        parent = str(Path(relative).parent)
        lines.extend([
            f'    mkdir -p "$BUNDLED_RUNTIME/{parent}" || report_exit refusal runtime-unavailable "@{{installer-could-not-stage-installer-runtime:d}}@"',
            f"    if ! cat > {target} <<'{delimiter}'",
            content[:-1],
            delimiter,
            '    then report_exit refusal runtime-unavailable "@{installer-could-not-write-installer-runtime:d}@"; fi',
            f'    chmod 0700 {target} || report_exit refusal runtime-unavailable "@{{installer-could-not-prepare-installer-runtime:d}}@"',
        ])
    lines.append(f'    EMBEDDED_PKG_HELPER_SHA256="{pkg_helper_sha256}"')
    lines.append("}")
    return "\n".join(lines)


INSTALL_HINT_PATH = "helpers/install-hint.sh.in"


def install_hint_block(repo_root: Path) -> str:
    """Read the shared hint block before rendering its installer strings."""
    content = (repo_root / INSTALL_HINT_PATH).read_text(encoding="utf-8")
    lines = content.splitlines()
    if (
        not content.endswith("\n")
        or lines[0] != "# BEGIN shared install_hint"
        or lines[-1] != "# END shared install_hint"
    ):
        raise Refusal("runtime-invalid", f"invalid shared helper boundary: {INSTALL_HINT_PATH}")
    return content[:-1]


# Released Linux updaters reject a script above this many UTF-8 bytes.
INSTALLER_SIZE_LIMIT = 1048576


_HEREDOC_OPEN = re.compile(r"""<<(-?)[ \t]*\\?(['"]?)([A-Za-z_][A-Za-z0-9_]*)\2""")


def strip_comment_lines(script: str) -> str:
    """Drop whole-line comments from a production build to stay under the size limit.

    The shebang, license lines, heredoc bodies, the shared install hint and the
    packed-reader markers stay byte for byte. A test compares bash's reading of both builds.
    """
    kept: list[str] = []
    closing: str | None = None
    tabs_allowed = False
    in_hint = False
    for number, line in enumerate(script.split("\n")):
        if closing is not None:
            kept.append(line)
            if (line.lstrip("\t") if tabs_allowed else line) == closing:
                closing = None
            continue
        body = line.lstrip()
        if body == "# BEGIN shared install_hint":
            in_hint = True
        if body.startswith("#"):
            if number == 0 or in_hint or body.startswith(("# packed-reader-", "# SPDX-", "# Copyright")):
                kept.append(line)
            if body == "# END shared install_hint":
                in_hint = False
            continue
        kept.append(line)
        opened = _HEREDOC_OPEN.search(line)
        if opened:
            tabs_allowed, closing = opened.group(1) == "-", opened.group(3)
    return "\n".join(kept)


def refuse_oversized_installer(script: str, *, limit: int) -> None:
    size = len(script.encode("utf-8"))
    if size > limit:
        raise Refusal("installer-too-large", f"installer is {size} bytes; the limit is {limit}")


def build_installer(
    repo_root: Path,
    output_path: Path,
    platform_pub_path: Path | None = None,
    platform_key_id: str | None = None,
    origin: str | None = None,
    override_installer_revision: int | None = None,
    is_production: bool = False,
    template_path: Path | None = None,
    native_test_pins: PinSet | None = None,
    pseudo_locale: bool = False,
    locale: str | None = None,
) -> Path:
    if template_path is None:
        template_path = repo_root / "install.sh.in"
    if not template_path.is_file():
        raise Refusal("template-missing", f"template file not found: {template_path}")

    if is_production and (pseudo_locale or (locale is not None and locale != "en-US")):
        raise Refusal(PRODUCTION_UNAVAILABLE, "production installer must use en-US")
    if pseudo_locale and locale is not None and locale != "en-US":
        raise Refusal("locale-conflict", "cannot combine --pseudo-locale with --locale")

    if is_production and any(
        value is not None
        for value in (
            platform_pub_path,
            platform_key_id,
            origin,
            override_installer_revision,
            native_test_pins,
            None if template_path == repo_root / "install.sh.in" else template_path,
        )
    ):
        raise Refusal(PRODUCTION_UNAVAILABLE, "production build forbids test seam overrides")

    resolved_origin = validate_origin(DEFAULT_ORIGIN if origin is None else origin)
    if override_installer_revision is not None and (
        type(override_installer_revision) is not int or override_installer_revision <= 0
    ):
        raise Refusal("installer-revision-invalid", "installer revision must be a positive integer")
    if platform_key_id is not None and KEY_ID_RE.fullmatch(platform_key_id) is None:
        raise Refusal("platform-key-id-invalid", "platform key ID must be exactly 16 ASCII hex digits")

    inst_rev, min_rev = load_revisions(repo_root)
    if override_installer_revision is not None:
        inst_rev = override_installer_revision

    native_pins = verify_native_pins(repo_root)
    if native_test_pins is not None:
        for name in native_pins:
            pin = getattr(native_test_pins, name)
            native_pins[name] = (pin.key_id, pin.pubkey)

    # Determine platform pin and test seam
    if is_production:
        test_seam = "0"
        prod_pub = repo_root / "pins" / "platform.pub"
        prod_keyid = repo_root / "pins" / "platform.keyid"
        if not prod_pub.is_file() or not prod_keyid.is_file():
            raise Refusal(
                PRODUCTION_UNAVAILABLE,
                "production platform pin is absent (pins/platform.pub and pins/platform.keyid required for production publication)",
            )
        plat_pin = load_pin_file(prod_pub)
        expected_id = prod_keyid.read_text(encoding="utf-8").strip().upper()
        if plat_pin.key_id != expected_id:
            raise Refusal(PIN_MISMATCH, f"platform key ID mismatch: {plat_pin.key_id} vs {expected_id}")
        plat_key_id = plat_pin.key_id
        plat_pubkey = plat_pin.pubkey
    else:
        test_seam = "1"
        if platform_pub_path is not None:
            plat_pin = load_pin_file(platform_pub_path)
            plat_key_id = platform_key_id.upper() if platform_key_id is not None else plat_pin.key_id
            plat_pubkey = plat_pin.pubkey
        else:
            # Check if production pins exist, otherwise refuse unless test seam key is provided
            prod_pub = repo_root / "pins" / "platform.pub"
            prod_keyid = repo_root / "pins" / "platform.keyid"
            if prod_pub.is_file() and prod_keyid.is_file():
                plat_pin = load_pin_file(prod_pub)
                plat_key_id = plat_pin.key_id
                plat_pubkey = plat_pin.pubkey
            else:
                raise Refusal(
                    PRODUCTION_UNAVAILABLE,
                    "platform public key not provided (use --platform-pub or supply pins/platform.pub)",
                )

        if platform_key_id is not None and plat_key_id != plat_pin.key_id:
            raise Refusal(PIN_MISMATCH, "supplied platform key ID does not match selected public pin")

    template_content = template_path.read_text(encoding="utf-8")

    substitutions = {
        "@INSTALLER_REVISION@": str(inst_rev),
        "@MINIMUM_INSTALLER_REVISION@": str(min_rev),
        "@PLATFORM_KEY_ID@": plat_key_id,
        "@PLATFORM_PUBKEY@": plat_pubkey,
        "@JOURNAL_KEY_ID@": native_pins["journal"][0],
        "@JOURNAL_PUBKEY@": native_pins["journal"][1],
        "@DESKTOP_KEY_ID@": native_pins["desktop"][0],
        "@DESKTOP_PUBKEY@": native_pins["desktop"][1],
        "@TMUX_KEY_ID@": native_pins["tmux"][0],
        "@TMUX_PUBKEY@": native_pins["tmux"][1],
        "@DEFAULT_ORIGIN@": resolved_origin,
        "@TEST_SEAM@": test_seam,
        "@BUNDLED_RUNTIME@": embedded_runtime(repo_root, is_production=is_production),
        "@INSTALL_HINT@": install_hint_block(repo_root),
        "@INSTALL_VERIFIER@": (repo_root / "helpers/install-verifier.sh").read_text(encoding="utf-8").rstrip("\n"),
    }

    if template_path != repo_root / "install.sh.in" and "@INSTALL_VERIFIER@" not in template_content:
        substitutions.pop("@INSTALL_VERIFIER@")

    result = template_content
    for placeholder, val in substitutions.items():
        if placeholder not in result:
            raise Refusal("placeholder-missing", f"template missing expected placeholder '{placeholder}'")
        result = result.replace(placeholder, val)

    # A locale or pseudo-locale flag is a one-catalog preview. Every other build
    # of the shipping template embeds the fresh languages and picks one at runtime.
    # Older qualification templates stay on the single English render.
    runtime = (
        template_path == repo_root / "install.sh.in"
        and not pseudo_locale
        and (locale is None or locale == "en-US")
    )
    if runtime:
        result = apply_runtime_catalog(
            result, repo_root, raw_hint=install_hint_block(repo_root), require_all=True,
        )
    else:
        catalog = read_locale_catalog(repo_root, locale=locale)
        require_all = template_path == repo_root / "install.sh.in"
        if pseudo_locale and require_all:
            raw_hint = install_hint_block(repo_root)
            if raw_hint in result:
                english = read_catalog(repo_root / "i18n/catalog/source/en-US.ftl")
                render_installer_strings(result, catalog, pseudo_locale=False, require_all=True)
                rendered_hint = render_installer_strings(
                    raw_hint, english, pseudo_locale=False, require_all=False,
                )
                result = result.replace(raw_hint, rendered_hint, 1)
                require_all = False
        result = render_installer_strings(
            result,
            catalog,
            pseudo_locale=pseudo_locale,
            require_all=require_all,
            english_only_contexts=ENGLISH_ONLY_CONTEXTS if pseudo_locale else frozenset(),
        )

    if is_production:
        result = strip_comment_lines(result)
        refuse_oversized_installer(result, limit=INSTALLER_SIZE_LIMIT)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result, encoding="utf-8")
    output_path.chmod(0o755)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Solstone POSIX platform installer")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Output script path")
    parser.add_argument("--platform-pub", type=Path, default=None, help="Test seam: path to platform public key")
    parser.add_argument("--platform-keyid", type=str, default=None, help="Test seam: platform key ID")
    parser.add_argument("--origin", type=str, default=None, help="Test seam: default download origin")
    parser.add_argument("--installer-revision", type=int, default=None, help="Test seam: override installer revision")
    parser.add_argument("--pseudo-locale", action="store_true", help="Render en-XA in a test build")
    parser.add_argument("--locale", type=str, default=None, help="Render a draft locale in a non-production build")
    parser.add_argument("--production", action="store_true", help="Build production installer")

    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent

    out_path = args.output or (repo_root / "dist" / "install.sh")

    try:
        build_installer(
            repo_root=repo_root,
            output_path=out_path,
            platform_pub_path=args.platform_pub,
            platform_key_id=args.platform_keyid,
            origin=args.origin,
            override_installer_revision=args.installer_revision,
            is_production=args.production,
            pseudo_locale=args.pseudo_locale,
            locale=args.locale,
        )
        print(f"Built installer: {out_path}")
        return 0
    except Refusal as err:
        print(f"ERROR: {err.name}: {err.detail or ''}", file=sys.stderr)
        return 1
    except Exception as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
