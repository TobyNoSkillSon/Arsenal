#!/bin/bash
# SPDX-License-Identifier: MIT
# Prints the GitHub release state of $GITHUB_REF_NAME in $GITHUB_REPOSITORY: missing, empty-draft, draft-with-assets or
# published (release.yml). `gh release view` also finds drafts (the REST tag endpoint does not); anything but
# "release not found" prints error, with gh's message on stderr.
set -uo pipefail
dir="${RUNNER_TEMP:-${TMPDIR:-/tmp}}"
if gh release view "$GITHUB_REF_NAME" --repo "$GITHUB_REPOSITORY" --json isDraft,assets > "$dir/release.json" 2> "$dir/release-error"; then
  jq -r 'if .isDraft == false then "published" elif .isDraft == true then (if (.assets | length) == 0 then "empty-draft" else "draft-with-assets" end) else "invalid" end' "$dir/release.json"
elif grep -q 'release not found' "$dir/release-error"; then
  echo missing
else
  cat "$dir/release-error" >&2; echo error
fi
