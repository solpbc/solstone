# Installer strings

Edit terminal messages in [the English catalog](catalog/source/en-US.ftl). The installer builder inserts them into the shell template, the shared install hint and the embedded parser and runtime diagnostics. `make check-installer-catalog` builds the production script and checks its references and shell syntax.

Keep the message ID when editing its wording. Each `argN` is bound by the message reference in the template. Arguments can carry shell expansions, paths, format specifiers or literal command text. Use each argument once and keep its binding in the template. The catalog accepts single-line Fluent patterns with text, variable placeables and quoted string placeables for significant whitespace. The help heredoc carries the option and example layout.

The production builder embeds en-US and every fresh qualified translation. The script picks one language at runtime. A missing or stale translation stays English, including when a neighbor in the same language is fresh. `--locale` builds a separate one-language preview, and omitted entries in that preview fall back to English. `--pseudo-locale` stays a preview. The production builder refuses both flags.

Released Linux updaters refuse an installer over 1,048,576 bytes, and every language adds to it. So the builder stores once each piece of text a translation repeats, with two characters standing for it in each message ([packed_text.py](../src/solstone_platform/packed_text.py)). The script puts the pieces back using shell string operations only. English is stored as written, so you can read the script before you run it.

The shared install hint, JSON output, and parser diagnostics stay English. The caller chooses was-found or was-not-found. The prerequisite subject does not have to start with Neither.

For a local preview of expanded text, build a separate script with `PYTHONPATH=src:tools python3 tools/build_installer.py --pseudo-locale -o /var/tmp/install-en-XA.sh`.

The [translation notes](catalog/metadata.json) describe the operational confirmation prompts. Keep command examples, answer tokens and protocol fields verbatim. Any legal or license text added to this surface stays verbatim English. The separate journal bootstrap and the programs it launches supply their own output.

## Draft locales

Draft translations live under `catalog/translations/<locale>.ftl` (for example `es-419`, `de` or `it`) with a lockfile at `catalog/source-lock.json` recording the SHA-256 of each message's English source text. For a local preview, pass `--locale <locale>` to `tools/build_installer.py`. When editing English prose in `catalog/source/en-US.ftl`, refresh `source-lock.json` without `--acknowledge` for any draft locale (`PYTHONPATH=src:tools python3 -m solstone_platform.installer_strings lock`) so edited draft entries stay marked stale until updated.
