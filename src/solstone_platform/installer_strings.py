# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Build-time rendering for the installer's portable Fluent patterns."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from collections.abc import Callable

from solstone_platform import packed_text
from solstone_platform.refusals import Refusal

ENGLISH_CATALOG = Path("i18n/catalog/source/en-US.ftl")
TRANSLATIONS_DIR = Path("i18n/catalog/translations")
SOURCE_LOCK = Path("i18n/catalog/source-lock.json")
LOCALE_TAG = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
ID = r"installer-[a-z0-9]+(?:-[a-z0-9]+)*"
DEFINITION = re.compile(rf"({ID}) = (.+)")
PLACEABLE = re.compile(r'\{ (?:\$arg([1-9][0-9]*)|"((?:[^"\\]|\\["\\]|\\u[0-9a-fA-F]{4})*)") \}')
BRACE = re.compile(r"[{}]")
ESCAPE = re.compile(r'\\(["\\]|u[0-9a-fA-F]{4})')
# Each reference names its source context: shell single (s), double (d),
# parameter default (b), trap (t), or printf single/double (q/p). The other
# contexts are AWK (a), help (h), JSON printf (j), JSON notice (n), and
# the prerequisite subject whose prefix chooses grammar (g).
REFERENCE = re.compile(rf"@\{{({ID}):([abdghjnpqst])(?: (\[.*?\]))?\}}@")


def invalid(detail: str) -> Refusal:
    return Refusal("installer-catalog-invalid", detail)


def parse_pattern(value: str, location: str) -> list[str | int]:
    pieces: list[str | int] = []
    index = 0
    while index < len(value):
        brace = BRACE.search(value, index)
        if brace is None:
            pieces.append(value[index:])
            break
        if brace.start() > index:
            pieces.append(value[index:brace.start()])
        match = PLACEABLE.match(value, brace.start())
        if match is None:
            raise invalid(f"{location}: unsupported Fluent placeable")
        argument, literal = match.groups()
        if argument:
            pieces.append(int(argument))
        else:
            pieces.append(ESCAPE.sub(
                lambda m: chr(int(m[1][1:], 16)) if m[1].startswith("u") else m[1],
                literal,
            ))
        index = match.end()
    return pieces


def read_catalog(path: Path) -> dict[str, list[str | int]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as err:
        raise invalid(f"cannot read {path}: {err}") from err
    catalog = {}
    for number, line in enumerate(lines, 1):
        if not line or line.startswith("#"):
            continue
        location = f"{path}:{number}"
        match = DEFINITION.fullmatch(line)
        if match is None:
            raise invalid(f"{location}: expected a Fluent message definition")
        key, value = match.groups()
        if key in catalog:
            raise invalid(f"{location}: duplicate message {key}")
        catalog[key] = parse_pattern(value, location)
    return catalog


_PSEUDO = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    "ÅƁÇÐËƑĠĦÏĴĶĻḾÑÖƤǪŔŠŦÜṼŴẊŸŽåƀçðëƒġħïĵķļḿñöƥǫŕšŧüṽŵẋÿž",
)
# Fixed brand marks preserved verbatim inside pseudo-locale spans.
_FIXED_MARKS = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:sol pbc|solstone\.me|solstone|vit)(?![A-Za-z0-9_/-]|\.[A-Za-z0-9])"
)
ENGLISH_ONLY_CONTEXTS = frozenset({"a", "j", "n"})


def _pseudo_segment(text: str) -> str:
    vowels = "ÅËÏÖÜåëïöü"
    return "".join(char * 2 if char in vowels else char for char in text.translate(_PSEUDO))


def pseudo(text: str) -> str:
    if not any("A" <= char <= "Z" or "a" <= char <= "z" for char in text):
        return text
    lead_len = len(text) - len(text.lstrip())
    trail_len = len(text) - len(text.rstrip())
    leading = text[:lead_len]
    trailing = text[len(text) - trail_len:] if trail_len else ""
    body = text[lead_len:len(text) - trail_len if trail_len else len(text)]
    parts: list[str] = []
    pos = 0
    for match in _FIXED_MARKS.finditer(body):
        if match.start() > pos:
            parts.append(_pseudo_segment(body[pos:match.start()]))
        parts.append(match.group(0))
        pos = match.end()
    if pos < len(body):
        parts.append(_pseudo_segment(body[pos:]))
    return f"{leading}\u27e6{''.join(parts)}\u27e7{trailing}"


def double_quoted(text: str) -> str:
    return re.sub(r'(["$\\' + chr(96) + r'])', r'\\\1', text)


def single_quoted(text: str) -> str:
    return text.replace("'", """'"'"'""")


def json_content(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)[1:-1]


def printf_content(text: str, quote: Callable[[str], str]) -> str:
    # The original format escapes, such as \n, are synthesized here.
    # A percent sign in prose is always literal.
    return r"\n".join(quote(line.replace("\\", "\\\\").replace("%", "%%")) for line in text.split("\n"))


def escape(text: str, context: str, key: str) -> str:
    if any((ord(char) < 32 and char not in "\n\t") or 0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise invalid(f"{key}: unsupported control character")
    if context not in {"p", "q"} and "\n" in text:
        raise invalid(f"{key}: a message in this context must fit on one line")
    if context == "h":
        return text
    if context == "b":
        return double_quoted(text).replace("}", r"\}")
    if context == "a":
        if "duplicate-key" in text:
            raise invalid(f"{key}: contains the manifest parser's duplicate-key token")
        return json_content(text)
    if context == "j":
        return printf_content(json_content(text), single_quoted)
    # These notices are interpolated directly into a JSON string. Their
    # existing bindings are architecture and component tokens or commands.
    if context == "n" and any(char in text for char in '"\\\t'):
        raise invalid(f"{key}: unsupported character in a JSON notice")
    if context == "p":
        return printf_content(text, double_quoted)
    if context == "q":
        return printf_content(text, single_quoted)
    if context == "s":
        return single_quoted(text)
    if context == "t":
        return single_quoted(double_quoted(text))
    return double_quoted(text)


def render_installer_strings(
    source: str,
    catalog: dict[str, list[str | int]],
    *,
    pseudo_locale: bool,
    require_all: bool,
    english_only_contexts: frozenset[str] = frozenset(),
) -> str:
    used = set()

    def replace(match: re.Match) -> str:
        key, context, raw_args = match.groups()
        if key not in catalog:
            raise invalid(f"missing message {key}")
        try:
            args = json.loads(raw_args) if raw_args else []
        except ValueError as err:
            raise invalid(f"{key}: invalid source arguments") from err
        pieces = catalog[key]
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise invalid(f"{key}: source arguments must be strings")
        if sorted(piece for piece in pieces if isinstance(piece, int)) != list(range(1, len(args) + 1)):
            raise invalid(f"{key}: message must use each source argument once")
        used.add(key)
        translate_piece = pseudo_locale and context not in english_only_contexts
        rendered = "".join(
            args[piece - 1] if isinstance(piece, int)
            else escape(pseudo(piece) if translate_piece else piece, context, key)
            for piece in pieces
        )
        if context == "h" and rendered == "SOLSTONE_HELP":
            raise invalid(f"{key}: help text matches the heredoc delimiter")
        return rendered

    result = REFERENCE.sub(replace, source)
    if "@{installer-" in result:
        raise invalid("malformed installer message reference")
    if require_all and used != catalog.keys():
        raise invalid(f"unreferenced messages: {', '.join(sorted(catalog.keys() - used))}")
    return result


def validate_locale_tag(locale: str) -> str:
    if not LOCALE_TAG.fullmatch(locale):
        raise invalid(f"invalid locale tag: {locale}")
    return locale


def read_raw_messages(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as err:
        raise invalid(f"cannot read {path}: {err}") from err
    messages: dict[str, str] = {}
    for number, line in enumerate(lines, 1):
        if not line or line.startswith("#"):
            continue
        location = f"{path}:{number}"
        match = DEFINITION.fullmatch(line)
        if match is None:
            raise invalid(f"{location}: expected a Fluent message definition")
        key, value = match.groups()
        if key in messages:
            raise invalid(f"{location}: duplicate message {key}")
        parse_pattern(value, location)
        messages[key] = value
    return messages


def hash_message_value(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_locale_catalog(
    repo_root: Path, locale: str | None = None
) -> dict[str, list[str | int]]:
    english = read_catalog(repo_root / ENGLISH_CATALOG)
    if locale is None or locale == "en-US":
        return english
    validate_locale_tag(locale)
    translation_path = repo_root / TRANSLATIONS_DIR / f"{locale}.ftl"
    if not translation_path.is_file():
        return english
    translated = read_catalog(translation_path)
    unknown = sorted(translated.keys() - english.keys())
    if unknown:
        raise invalid(f"{translation_path}: unknown message IDs: {', '.join(unknown)}")
    merged = dict(english)
    for key, pieces in translated.items():
        en_args = sorted(p for p in english[key] if isinstance(p, int))
        tr_args = sorted(p for p in pieces if isinstance(p, int))
        if tr_args != en_args:
            raise invalid(f"{translation_path}: {key}: argument mismatch vs en-US")
        merged[key] = pieces
    return merged


def load_source_lock(lock_path: Path) -> dict:
    if not lock_path.is_file():
        return {"schema_version": 1, "source_locale": "en-US", "messages": {}}
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("messages"), dict):
        raise invalid(f"invalid source-lock schema: {lock_path}")
    return data


def update_source_lock(
    repo_root: Path,
    *,
    acknowledge_locale: str | None = None,
    ids: set[str] | None = None,
) -> dict:
    en_messages = read_raw_messages(repo_root / ENGLISH_CATALOG)
    lock_path = repo_root / SOURCE_LOCK
    existing = load_source_lock(lock_path)
    existing_msgs = existing.get("messages", {})

    tr_messages: dict[str, str] = {}
    if acknowledge_locale is not None:
        validate_locale_tag(acknowledge_locale)
        if acknowledge_locale == "en-US":
            raise invalid("cannot acknowledge source locale en-US")
        tr_path = repo_root / TRANSLATIONS_DIR / f"{acknowledge_locale}.ftl"
        if tr_path.is_file():
            tr_messages = read_raw_messages(tr_path)
            unknown = sorted(tr_messages.keys() - en_messages.keys())
            if unknown:
                raise invalid(f"{tr_path}: unknown message IDs: {', '.join(unknown)}")
        if ids is not None:
            bad = sorted(ids - set(tr_messages.keys()))
            if bad:
                raise invalid(
                    f"cannot acknowledge {acknowledge_locale} IDs absent from {tr_path}: {', '.join(bad)}"
                )
        ack_targets = set(tr_messages.keys()) if ids is None else ids
    else:
        ack_targets = set()

    out_messages: dict[str, dict] = {}
    for key in sorted(en_messages):
        src_hash = hash_message_value(en_messages[key])
        prev = existing_msgs.get(key, {})
        prev_tr = dict(prev.get("translations", {})) if isinstance(prev, dict) else {}
        if acknowledge_locale is not None and key in ack_targets:
            prev_tr[acknowledge_locale] = src_hash
        out_messages[key] = {
            "source": src_hash,
            "translations": dict(sorted(prev_tr.items())),
        }

    result = {
        "schema_version": 1,
        "source_locale": "en-US",
        "messages": out_messages,
    }
    lock_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def locale_status(repo_root: Path, locale: str, ids: set[str] | None = None) -> dict:
    validate_locale_tag(locale)
    en_messages = read_raw_messages(repo_root / ENGLISH_CATALOG)
    lock_data = load_source_lock(repo_root / SOURCE_LOCK)
    lock_msgs = lock_data.get("messages", {})
    tr_path = repo_root / TRANSLATIONS_DIR / f"{locale}.ftl"
    tr_messages = read_raw_messages(tr_path) if tr_path.is_file() else {}
    target_ids = sorted(en_messages.keys() if ids is None else (ids & en_messages.keys()))

    fresh: list[str] = []
    stale: list[str] = []
    missing: list[str] = []
    for key in target_ids:
        src_hash = hash_message_value(en_messages[key])
        if key not in tr_messages:
            missing.append(key)
            continue
        ack = lock_msgs.get(key, {}).get("translations", {}).get(locale)
        if ack == src_hash:
            fresh.append(key)
        else:
            stale.append(key)
    return {
        "locale": locale,
        "fresh": fresh,
        "stale": stale,
        "missing": missing,
    }


# Packaged languages the installer can speak. en-US is the source catalog.
QUALIFIED_LOCALES = ("es-419", "de", "it", "te", "th", "hi", "my", "zh-Hans", "fr", "pt-BR", "id", "ja", "ko", "mr", "vi")
HELP_BLOCK = re.compile(
    r"print_help\(\) \{\n(?P<indent> *)cat <<'SOLSTONE_HELP'\n(?P<body>.*)\nSOLSTONE_HELP\n\}",
    re.DOTALL,
)
PRINTF_LINE = re.compile(
    rf"""^(?P<indent>[ \t]*)printf (?P<quote>['"])@\{{(?P<key>{ID}):[pq](?P<raw> \[.*?\])?\}}@(?P=quote)(?P<rest>.*)$""",
    re.MULTILINE,
)
RUNTIME_CONTEXTS = frozenset({"d", "b", "g", "t", "p", "q", "h"})


def shell_single(text: str) -> str:
    return "'" + text.replace("'", """'"'"'""") + "'"


def quote_shell_arg(text: str) -> str:
    # A source argument is a shell expression. `$` and `"` stay so a
    # binding and a nested command substitution keep their own syntax.
    # A backslash or backtick is data; no current argument uses either
    # as syntax. Message bodies are quoted separately.
    escaped = text.replace("\\", "\\\\").replace("`", "\\`")
    return f'"{escaped}"'


def message_command(pieces: list[str | int]) -> str:
    if not pieces:
        return "printf '%s' ''"
    arguments = [
        f'"${piece}"' if isinstance(piece, int) else shell_single(piece)
        for piece in pieces
    ]
    return "printf '" + ("%s" * len(pieces)) + "' " + " ".join(arguments)


def _index_set(pieces: list[str | int]) -> list[int]:
    return sorted(piece for piece in pieces if isinstance(piece, int))


def fresh_locale_messages(
    repo_root: Path, locale: str, english: dict[str, list[str | int]],
) -> dict[str, list[str | int]]:
    """English sentences, overlaid with fresh translations in catalog order."""
    path = repo_root / TRANSLATIONS_DIR / f"{locale}.ftl"
    if not path.is_file():
        return dict(english)
    translated = read_catalog(path)
    unknown = sorted(translated.keys() - english.keys())
    if unknown:
        raise invalid(f"{path}: unknown message IDs: {', '.join(unknown)}")
    fresh = set(locale_status(repo_root, locale)["fresh"])
    merged = dict(english)
    for key, pieces in translated.items():
        if key in fresh and _index_set(pieces) == _index_set(english[key]):
            merged[key] = pieces
    return merged


def rewrite_printf_calls(source: str) -> str:
    """Turn printf message refs into direct writes so a trailing newline survives."""

    def replace(match: re.Match) -> str:
        key = match.group("key")
        raw = match.group("raw")
        if raw:
            try:
                args = json.loads(raw)
            except ValueError as err:
                raise invalid(f"{key}: invalid source arguments") from err
            if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
                raise invalid(f"{key}: source arguments must be strings")
            if args == ["%s"]:
                # The next shell word is the value that used to fill %s.
                rendered = ""
            elif any(arg == "%s" for arg in args):
                raise invalid(f"{key}: mixed printf arguments")
            else:
                rendered = " " + " ".join(quote_shell_arg(arg) for arg in args)
        else:
            rendered = ""
        indent = match.group("indent")
        call = f"solstone_msg {key}{rendered}{match.group('rest')}"
        if "/dev/tty" in match.group("rest"):
            # macOS sh is bash 3.2. An assignment before a function survives
            # the call there, so a later stderr sentence would follow the tty
            # language. The subshell ends the assignment with the write.
            return f"{indent}(SOLSTONE_LANG=$SOLSTONE_HUMAN_LANG {call})"
        return f"{indent}{call}"

    return PRINTF_LINE.sub(replace, source)


def rewrite_runtime_calls(source: str) -> str:
    def replace(match: re.Match) -> str:
        key, context, raw_args = match.groups()
        if context not in {"d", "b", "g", "t"}:
            return match.group(0)
        try:
            args = json.loads(raw_args) if raw_args else []
        except ValueError as err:
            raise invalid(f"{key}: invalid source arguments") from err
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise invalid(f"{key}: source arguments must be strings")
        if context in {"b", "t"} and args:
            raise invalid(f"{key}: this context does not take arguments")
        quoted = " ".join(quote_shell_arg(arg) for arg in args)
        return f"$(solstone_msg {key}" + (f" {quoted}" if quoted else "") + ")"

    return REFERENCE.sub(replace, source)


def bind_tty_messages(source: str) -> str:
    """A prompt written to /dev/tty speaks the human language even when stderr is a file."""
    lines = []
    for line in source.split("\n"):
        if "/dev/tty" in line and "$(solstone_msg " in line:
            line = line.replace(
                "$(solstone_msg ",
                "$(SOLSTONE_LANG=$SOLSTONE_HUMAN_LANG solstone_msg ",
            )
        lines.append(line)
    return "\n".join(lines)


def keep_unknown_argument_newline(source: str) -> str:
    """Keep a trailing newline in this one argument. Every other sentence stays lazy."""
    needle = (
        'report_exit "refusal" "unknown-argument" '
        '"$(solstone_msg installer-unknown-argument "$1")"'
    )
    found = 0
    lines = []
    for line in source.split("\n"):
        if needle not in line:
            lines.append(line)
            continue
        found += 1
        indent = line[:len(line) - len(line.lstrip(" \t"))]
        lines.append(
            indent + "_sol_unknown=$(solstone_msg installer-unknown-argument \"$1\"; printf '%s' x)"
        )
        lines.append(indent + 'report_exit "refusal" "unknown-argument" "${_sol_unknown%x}"')
    if found != 1:
        raise invalid("unknown-argument refusal was not the one written call")
    return "\n".join(lines)


def _heredoc_lines(delimiter: str, body: str, opening: str) -> list[str]:
    if any(line == delimiter for line in body.split("\n")):
        raise invalid(f"help text contains the heredoc delimiter {delimiter}")
    return [opening, body, delimiter]


def replace_help(source: str, repo_root: Path, english: dict[str, list[str | int]]) -> str:
    found = HELP_BLOCK.search(source)
    if found is None:
        raise invalid("print_help heredoc not found")
    body = found.group("body")
    for ref in REFERENCE.finditer(body):
        if ref.group(2) != "h":
            raise invalid(f"{ref.group(1)}: help contains a non-help message")
    english_body = render_installer_strings(body, english, pseudo_locale=False, require_all=False)
    arms = [
        "print_help() {",
        "    if [ -t 1 ]; then",
        "        _sol_help=$SOLSTONE_HUMAN_LANG",
        "    else",
        "        _sol_help=en-US",
        "    fi",
        '    case "$_sol_help" in',
    ]
    for locale in QUALIFIED_LOCALES:
        catalog = fresh_locale_messages(repo_root, locale, english)
        rendered = render_installer_strings(body, catalog, pseudo_locale=False, require_all=False)
        if rendered == english_body:
            continue
        delimiter = "SOLSTONE_HELP_" + locale.replace("-", "_")
        arms.append(f"        {locale})")
        arms.extend(_heredoc_lines(delimiter, rendered, f"            cat <<'{delimiter}'"))
        arms.append("            return")
        arms.append("            ;;")
    arms.append("    esac")
    arms.extend(_heredoc_lines("SOLSTONE_HELP", english_body, "    cat <<'SOLSTONE_HELP'"))
    arms.append("}")
    return source[:found.start()] + "\n".join(arms) + source[found.end():]


def reject_embedded_newlines(catalog: dict[str, list[str | int]], keys: set[str]) -> None:
    """A runtime body keeps the one-line rule of every context that calls it."""
    for key in keys:
        pieces = catalog.get(key)
        if pieces and any(isinstance(piece, str) and "\n" in piece for piece in pieces):
            raise invalid(f"{key}: a message in this context must fit on one line")


# Separators catalog text cannot contain. Newlines and tabs can, and stay in the sentence.
PACK_FS = "\x1c"
PACK_US = "\x1f"
PACK_RS = "\x1e"


def pack_record(pieces: list[str | int], key: str) -> str:
    parts: list[str] = []
    for piece in pieces:
        if isinstance(piece, int):
            if piece < 1:
                raise invalid(f"{key}: argument index must be positive")
            parts.append(f"{PACK_RS}{piece}")
            continue
        if not packed_text.RESERVED.isdisjoint(piece) or PACK_FS in piece or PACK_US in piece or PACK_RS in piece:
            raise invalid(f"{key}: unsupported control character")
        parts.append(piece)
    return PACK_US.join(parts)


def pack_language(
    keys: list[str],
    catalog: dict[str, list[str | int]],
    english: dict[str, list[str | int]],
) -> str:
    return PACK_FS.join(pack_record(catalog.get(key, english[key]), key) for key in keys)


def _pack_token(locale: str) -> str:
    return "SOLSTONE_PACK_" + locale.replace("-", "_")


def _load_name(locale: str) -> str:
    return "_sol_load_" + locale.replace("-", "_")


def _quoted_heredoc(command: str, delimiter: str, body: str) -> str:
    if any(line == delimiter for line in body.split("\n")):
        raise invalid(f"packed text contains the heredoc delimiter {delimiter}")
    return f"{command} <<'{delimiter}'\n{body}\n{delimiter}\n"


def number_runtime_calls(source: str, ids: list[str]) -> str:
    """Replace literal message ids. The test seam's variable call stays an id."""
    index = {key: str(number) for number, key in enumerate(ids, start=1)}
    pattern = re.compile(rf"solstone_msg ({ID})")

    def replace(match: re.Match) -> str:
        key = match.group(1)
        number = index.get(key)
        if number is None:
            raise invalid(f"{key}: not a runtime message")
        return f"solstone_msg {number}"

    return pattern.sub(replace, source)


def emit_runtime_messages(
    english: dict[str, list[str | int]],
    locales: dict[str, dict[str, list[str | int]]],
) -> str:
    """One shell function. Every language uses the same record numbers."""
    keys = sorted(english)
    languages = ("en-US", *QUALIFIED_LOCALES)
    names = "\n".join(keys)
    if any(line == "SOLSTONE_PACK_IDS" for line in names.split("\n")):
        raise invalid("packed text contains the heredoc delimiter SOLSTONE_PACK_IDS")
    parts = [
        "# Packed sentences are data. This reader prints them and does not run them.",
        "# packed-reader-start",
        f"_sol_pack_fs='{PACK_FS}'",
        f"_sol_pack_us='{PACK_US}'",
        f"_sol_pack_rs='{PACK_RS}'",
        f"_sol_pack_gs='{packed_text.WORD}'",
        f"_sol_pack_em='{packed_text.GROUP}'",
        f"_sol_pack_leads='{packed_text.LEADS}'",
        f"_sol_pack_codes='{packed_text.CODES}'",
        "_sol_pack_nl='\n'",
        "_sol_pack_load() {",
        "    _sol_pack_blob=",
        "    _sol_pack_sep=",
        '    while IFS= read -r _sol_pack_line || [ -n "$_sol_pack_line" ]; do',
        '        _sol_pack_blob="${_sol_pack_blob}${_sol_pack_sep}${_sol_pack_line}"',
        '        _sol_pack_sep=$_sol_pack_nl',
        "    done",
        "}",
        "_sol_pack_resolve() {",
        "    _sol_pack_n=0",
        "    _sol_pack_found=",
        '    while IFS= read -r _sol_pack_name || [ -n "$_sol_pack_name" ]; do',
        "        _sol_pack_n=$((_sol_pack_n + 1))",
        '        if [ "$_sol_pack_name" = "$_sol_pack_id" ]; then',
        '            _sol_pack_found=$_sol_pack_n',
        "            break",
        "        fi",
        "    done <<'SOLSTONE_PACK_IDS'",
        names,
        "SOLSTONE_PACK_IDS",
        '    if [ -n "$_sol_pack_found" ]; then',
        '        _sol_pack_id=$_sol_pack_found',
        "    else",
        "        _sol_pack_id=",
        "    fi",
        "}",
        "_sol_pack_select() {",
        "    _sol_pack_left=$_sol_pack_id",
        '    _sol_pack_tail=$_sol_pack_blob',
        '    while [ "$_sol_pack_left" -gt 0 ]; do',
        '        case "$_sol_pack_tail" in',
        '            *"$_sol_pack_fs"*)',
        '                _sol_pack_tail=${_sol_pack_tail#*"$_sol_pack_fs"}',
        "                ;;",
        "            *)",
        "                _sol_pack_tail=",
        "                break",
        "                ;;",
        "        esac",
        "        _sol_pack_left=$((_sol_pack_left - 1))",
        "    done",
        '    case "$_sol_pack_tail" in',
        '        *"$_sol_pack_fs"*)',
        '            _sol_pack_rec=${_sol_pack_tail%%"$_sol_pack_fs"*}',
        "            ;;",
        "        *)",
        '            _sol_pack_rec=$_sol_pack_tail',
        "            ;;",
        "    esac",
        "}",
        "# Two characters stand for a repeated piece, which can hold others. Put each one back.",
        "_sol_pack_spell() {",
        '    _sol_pack_words=${_sol_pack_blob%%"$_sol_pack_fs"*}',
        '    [ -n "$_sol_pack_words" ] || return 0',
        '    _sol_pack_tail=$_sol_pack_rec',
        "    _sol_pack_rec=",
        "    while :; do",
        '        _sol_pack_head=${_sol_pack_tail%%["$_sol_pack_leads"]*}',
        '        _sol_pack_rec=$_sol_pack_rec$_sol_pack_head',
        '        _sol_pack_tail=${_sol_pack_tail#"$_sol_pack_head"}',
        '        [ -n "$_sol_pack_tail" ] || return 0',
        '        _sol_pack_after=${_sol_pack_tail#??}',
        '        _sol_pack_code=${_sol_pack_tail%"$_sol_pack_after"}',
        '        _sol_pack_skip=${_sol_pack_leads%%"${_sol_pack_code%?}"*}',
        '        _sol_pack_left=${#_sol_pack_skip}',
        '        _sol_pack_word=$_sol_pack_words',
        '        while [ "$_sol_pack_left" -gt 0 ]; do',
        '            _sol_pack_word=${_sol_pack_word#*"$_sol_pack_em"}',
        "            _sol_pack_left=$((_sol_pack_left - 1))",
        "        done",
        '        _sol_pack_word=${_sol_pack_word%%"$_sol_pack_em"*}',
        '        _sol_pack_skip=${_sol_pack_codes%%"${_sol_pack_code#?}"*}',
        '        _sol_pack_left=${#_sol_pack_skip}',
        '        while [ "$_sol_pack_left" -gt 0 ]; do',
        '            _sol_pack_word=${_sol_pack_word#*"$_sol_pack_gs"}',
        "            _sol_pack_left=$((_sol_pack_left - 1))",
        "        done",
        '        _sol_pack_tail=${_sol_pack_word%%"$_sol_pack_gs"*}$_sol_pack_after',
        "    done",
        "}",
    ]
    for locale in languages:
        catalog = english if locale == "en-US" else locales.get(locale, english)
        body = pack_language(keys, catalog, english)
        # English stays as written, so the script can be read before it is run.
        body = PACK_FS + body if locale == "en-US" else packed_text.pack_text(body)
        parts.append(f"{_load_name(locale)}() {{")
        parts.append(_quoted_heredoc("    _sol_pack_load", _pack_token(locale), body).rstrip("\n"))
        parts.append("}")
    select_arms = "\n".join(f"        {locale}) {_load_name(locale)} ;;" for locale in languages)
    known = "|".join(languages)
    parts.extend([
        "solstone_msg() {",
        "    _sol_pack_id=$1",
        '    case "$_sol_pack_id" in',
        '        ""|*[!0-9]*)',
        "            _sol_pack_resolve",
        "            ;;",
        "    esac",
        '    case "$_sol_pack_id" in',
        '        ""|*[!0-9]*)',
        "            return",
        "            ;;",
        "    esac",
        "    shift",
        '    _sol_pack_want=${SOLSTONE_LANG:-en-US}',
        '    case "$_sol_pack_want" in',
        f"        {known}) ;;",
        "        *) _sol_pack_want=en-US ;;",
        "    esac",
        '    if [ "${_sol_pack_loaded:-}" != "$_sol_pack_want" ]; then',
        "        # dash 0.5.13.1 and 0.5.13.2 misread accented letters, so they show English.",
        "        IFS= read -r _sol_pack_line <<'SOLSTONE_READ_CHECK'",
        "é",
        "SOLSTONE_READ_CHECK",
        """        [ "$_sol_pack_line" = 'é' ] || _sol_pack_want=en-US""",
        '        case "$_sol_pack_want" in',
        select_arms,
        "        esac",
        '        _sol_pack_loaded=$_sol_pack_want',
        "    fi",
        "    _sol_pack_select",
        "    _sol_pack_spell",
        '    _sol_pack_tail=$_sol_pack_rec',
        "    while :; do",
        '        case "$_sol_pack_tail" in',
        '            *"$_sol_pack_us"*)',
        '                _sol_pack_piece=${_sol_pack_tail%%"$_sol_pack_us"*}',
        '                _sol_pack_tail=${_sol_pack_tail#*"$_sol_pack_us"}',
        "                _sol_pack_done=0",
        "                ;;",
        "            *)",
        '                _sol_pack_piece=$_sol_pack_tail',
        "                _sol_pack_done=1",
        "                ;;",
        "        esac",
        '        case "$_sol_pack_piece" in',
        '            "$_sol_pack_rs"*)',
        '                _sol_pack_n=${_sol_pack_piece#"$_sol_pack_rs"}',
        "                _sol_pack_k=0",
        "                _sol_pack_val=",
        '                for _sol_pack_arg in "$@"; do',
        "                    _sol_pack_k=$((_sol_pack_k + 1))",
        '                    if [ "$_sol_pack_k" -eq "$_sol_pack_n" ]; then',
        '                        _sol_pack_val=$_sol_pack_arg',
        "                        break",
        "                    fi",
        "                done",
        "                printf '%s' \"$_sol_pack_val\"",
        "                ;;",
        "            *)",
        "                printf '%s' \"$_sol_pack_piece\"",
        "                ;;",
        "        esac",
        '        if [ "$_sol_pack_done" -eq 1 ]; then',
        "            break",
        "        fi",
        "    done",
        "}",
        "# packed-reader-end",
    ])
    return "\n".join(parts) + "\n"


def apply_runtime_catalog(source: str, repo_root: Path, *, raw_hint: str, require_all: bool) -> str:
    """Embed every fresh translation and leave parser, JSON, and the shared hint in English."""
    english = read_catalog(repo_root / ENGLISH_CATALOG)
    one_line = {
        match.group(1)
        for match in REFERENCE.finditer(source)
        if match.group(2) in {"d", "b", "g", "t"}
    }
    render_installer_strings(source, english, pseudo_locale=False, require_all=require_all)
    if raw_hint not in source:
        raise invalid("shared install hint was not substituted")
    rendered_hint = render_installer_strings(raw_hint, english, pseudo_locale=False, require_all=False)
    source = source.replace(raw_hint, rendered_hint, 1)
    source = replace_help(source, repo_root, english)
    source = rewrite_printf_calls(source)
    source = rewrite_runtime_calls(source)
    source = keep_unknown_argument_newline(source)
    source = bind_tty_messages(source)
    leftover = [match.group(0) for match in REFERENCE.finditer(source) if match.group(2) in RUNTIME_CONTEXTS]
    if leftover:
        raise invalid("runtime rewrite left " + leftover[0])
    source = render_installer_strings(source, english, pseudo_locale=False, require_all=False)
    # Ids come from the calls that remain after the hint and help are rendered.
    message_ids = sorted(set(re.findall(rf"solstone_msg ({ID})", source)))
    source = number_runtime_calls(source, message_ids)
    locales = {locale: fresh_locale_messages(repo_root, locale, english) for locale in QUALIFIED_LOCALES}
    reject_embedded_newlines(english, one_line)
    for catalog in locales.values():
        reject_embedded_newlines(catalog, one_line)
    runtime_english = {key: english[key] for key in message_ids}
    runtime_locales = {
        locale: {key: catalog.get(key, english[key]) for key in message_ids}
        for locale, catalog in locales.items()
    }
    function = emit_runtime_messages(runtime_english, runtime_locales)
    needle = "\nmain() {\n"
    if source.count(needle) != 1:
        raise invalid("expected one main function")
    return source.replace(needle, "\n" + function + "\nmain() {\n", 1)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage installer string catalog locks and draft status.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_lock = sub.add_parser("lock", help="Refresh i18n/catalog/source-lock.json")
    p_lock.add_argument("--root", type=Path, default=Path("."))
    p_lock.add_argument("--acknowledge", default=None)
    p_lock.add_argument("--ids-file", type=Path, default=None)

    p_status = sub.add_parser("status", help="Inspect draft locale freshness")
    p_status.add_argument("--root", type=Path, default=Path("."))
    p_status.add_argument("--locale", required=True)
    p_status.add_argument("--ids-file", type=Path, default=None)
    p_status.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    root = args.root.resolve()
    ids: set[str] | None = None
    if args.ids_file is not None:
        ids = {
            line.strip()
            for line in args.ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }

    if args.command == "lock":
        update_source_lock(root, acknowledge_locale=args.acknowledge, ids=ids)
        return 0
    report = locale_status(root, args.locale, ids=ids)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(
            f"{report['locale']}: fresh={len(report['fresh'])} "
            f"stale={len(report['stale'])} missing={len(report['missing'])}"
        )
    return 1 if report["stale"] else 0


if __name__ == "__main__":
    sys.exit(_main())
