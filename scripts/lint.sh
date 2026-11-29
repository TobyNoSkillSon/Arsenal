#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# First-party Swift layout + rules. Run through scripts/mlock work.
# scripts/lint.sh [--fix] [path…] checks all first-party Swift, or only matching files/directories.
set -euo pipefail
cd "$(dirname "$0")/.."
SWIFT_FORMAT=/Library/Developer/CommandLineTools/usr/bin/swift-format
[[ -x "$SWIFT_FORMAT" ]] || SWIFT_FORMAT="$(xcrun --find swift-format)"
command -v swiftlint >/dev/null || { echo 'lint: install SwiftLint 0.65.1 (brew install swiftlint)' >&2; exit 1; }
fix=false
if [[ "${1:-}" == --fix ]]; then fix=true; shift; fi
files=()
while IFS= read -r file; do files+=("$file"); done < <(/usr/bin/python3 - "$@" <<'PY'
import pathlib, re, subprocess, sys
# One list of what is linted: `included` and `excluded` in .swiftlint.yml (each entry a file or a folder).
lists, section = dict(included=[], excluded=[]), None
for line in pathlib.Path('.swiftlint.yml').read_text().splitlines():
    if re.match(r'^\S', line): section = line.split(':')[0] if line.split(':')[0] in lists else None
    elif section and line.lstrip().startswith('- '): lists[section].append(line.split('- ', 1)[1].split('#')[0].strip().rstrip('/'))
under = lambda path, entries: any(path == entry or path.startswith(entry + '/') for entry in entries)
paths = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '*.swift'], text=True).splitlines()
for path in sorted(set(paths)):
    if not under(path, lists['included']) or under(path, lists['excluded']) or not pathlib.Path(path).is_file(): continue
    if sys.argv[1:] and not any(path == p.rstrip('/') or path.startswith(p.rstrip('/') + '/') for p in sys.argv[1:]): continue
    print(path)
PY
)
(( ${#files[@]} > 0 )) || { echo 'lint: no first-party Swift files matched' >&2; exit 1; }
export SCRIPT_INPUT_FILE_COUNT="${#files[@]}"
for ((i=0; i<${#files[@]}; i++)); do export "SCRIPT_INPUT_FILE_$i=${files[$i]}"; done
export XCODE_DEFAULT_TOOLCHAIN_OVERRIDE="${XCODE_DEFAULT_TOOLCHAIN_OVERRIDE:-/Library/Developer/CommandLineTools}"
if $fix; then
  swiftlint lint --fix --quiet --use-script-input-files
  "$SWIFT_FORMAT" format --configuration .swift-format --in-place --parallel "${files[@]}"
fi
# Cache only a complete successful pass, keyed by every selected input, rules and tool binaries.
lint_key=$(/usr/bin/python3 scripts/build-cache.py key --context "$(stat -f '%m:%z' "$SWIFT_FORMAT" "$(command -v swiftlint)")" \
  .swift-format .swiftlint.yml scripts/lint.sh "${files[@]}")
lint_receipt="$PWD/.build/lint/$lint_key.json"
if ! $fix && /usr/bin/python3 scripts/build-cache.py check --key "$lint_key" --receipt "$lint_receipt"; then
  echo "lint: ${#files[@]} unchanged files clean"; exit 0
fi
"$SWIFT_FORMAT" lint --strict --configuration .swift-format --parallel "${files[@]}"
swiftlint lint --strict --quiet --use-script-input-files
/usr/bin/python3 scripts/build-cache.py record --key "$lint_key" --receipt "$lint_receipt"
echo "lint: ${#files[@]} files clean"
