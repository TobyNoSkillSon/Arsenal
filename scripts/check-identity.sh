#!/bin/bash
# Check, before a build depends on it, that codesign can use "Arsenal Release Signing" without a keychain prompt.
# The identity is never created here and never lives in the login keychain. The maintainer's release keychain wrapper
# (locally) and ci-keychain.sh import (CI) both set ARSENAL_SIGN_IDENTITY and ARSENAL_SIGN_KEYCHAIN. Other local builds sign
# with their own identity: ARSENAL_ALLOW_OTHER_IDENTITY=1 ARSENAL_SIGN_IDENTITY=<sha1> (such an app takes no updates).
set -euo pipefail
source "$(dirname "$0")/pkg-lib.sh"
IDENTITY="$(resolve_identity)"
security find-identity -p codesigning ${ARSENAL_SIGN_KEYCHAIN:+"$ARSENAL_SIGN_KEYCHAIN"} | grep -Fq -- "$IDENTITY" \
  || die "$SIGN_NAME ($IDENTITY) is not available to codesign. To sign, set ARSENAL_SIGN_IDENTITY and ARSENAL_SIGN_KEYCHAIN (CI: scripts/ci-keychain.sh import), or for a local build sign with your own identity: ARSENAL_ALLOW_OTHER_IDENTITY=1 ARSENAL_SIGN_IDENTITY=<sha1>"
probe="$(mktemp "${TMPDIR:-/tmp}/arsenal-probe.XXXXXX")"
trap 'rm -f "$probe"' EXIT
cp /usr/bin/true "$probe"
perl -e 'alarm 30; exec @ARGV' codesign ${ARSENAL_SIGN_KEYCHAIN:+--keychain "$ARSENAL_SIGN_KEYCHAIN"} --force --timestamp=none --sign "$IDENTITY" "$probe" 2>/dev/null \
  || die "codesign cannot use $SIGN_NAME without a prompt; the keychain in ARSENAL_SIGN_KEYCHAIN needs its partition list (security set-key-partition-list)"
echo "identity: $SIGN_NAME $IDENTITY"
