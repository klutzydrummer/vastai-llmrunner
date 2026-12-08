#!/bin/sh
# fake arm-deadman.sh: records args+prefix; fails if FAKE_ARM_FAIL set
echo "$1 $2 ${UNIT_PREFIX:-vast-deadman}" >> "$FAKE_DIR/arm"
[ -z "${FAKE_ARM_FAIL:-}" ]
