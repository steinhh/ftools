#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if ! command -v cppcheck >/dev/null 2>&1; then
    echo "cppcheck is required; install it with 'brew install cppcheck' or 'sudo apt-get install cppcheck'." >&2
    exit 127
fi

find src/ftoolss -type f \( -name '*_ext.c' -o -path 'src/ftoolss/fmpfit/cmpfit-1.5/mpfit.c' \) -print0 |
    xargs -0 cppcheck \
        --enable=warning,performance,portability \
        --error-exitcode=1 \
        --inline-suppr \
        --suppress=missingIncludeSystem \
        --language=c \
        --std=c99 \
        -I src/ftoolss/fmpfit