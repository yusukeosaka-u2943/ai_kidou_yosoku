#!/usr/bin/env bash
# v4 compatibility entry: same arguments, current-block-only workflow.
set -euo pipefail
exec bash "$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_blockwise.sh" "$@"
