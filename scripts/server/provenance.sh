#!/usr/bin/env bash
# Write what a run needs to be reproduced and judged: code version, libraries, machine, pinning, environment overrides.
#
#   scripts/server/provenance.sh <output file>        # e.g. logs/<run>_machine/provenance.txt  (after `. scripts/server/env.sh`)
#
# The code version comes from the git checkout, or from the GIT_COMMIT file that scripts/server/deploy.sh writes next to the
# copied sources (the server holds no .git).
set -uo pipefail

OUT="${1:?usage: provenance.sh <output file>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
mkdir -p "$(dirname "$OUT")"

section() { printf '\n===== %s =====\n' "$1"; }
{
  section "when / where"
  date -Is; hostname; uname -srvm

  section "code"
  if [ -d "$REPO/.git" ]; then
    git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --short | head -50
  elif [ -f "$REPO/GIT_COMMIT" ]; then
    cat "$REPO/GIT_COMMIT"
  else
    echo "no git checkout and no GIT_COMMIT file"
  fi

  section "machine"
  lscpu | grep -E 'Model name|Thread|Core|Socket|^CPU\(s\)|MHz|L2|L3|Hypervisor|Virtualization'
  free -m
  echo "pinned CPUs (one thread per physical core): $("$HERE/cpu_layout.sh")"
  echo "cpu governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"

  section "interpreters"
  command -v python; python --version
  rustc --version 2>/dev/null || echo "rustc not on PATH"
  python - <<'EOF'
import hashlib, rust_alns_py
path = rust_alns_py.__file__
print("rust_alns_py:", path)
print("rust_alns_py sha256:", hashlib.sha256(open(path, "rb").read()).hexdigest())
print("engine default fuel price:", rust_alns_py.fuel_price_nok_per_tonne())
EOF

  section "environment overrides"
  env | grep -E '^(PSVPP_|OMP_|MKL_|OPENBLAS_|RL_RUN_ID|PYO3_)' | sort || true

  section "pip freeze"
  pip freeze
} > "$OUT" 2>&1
echo "provenance written to $OUT"
