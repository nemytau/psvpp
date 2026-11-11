#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 24.04 server for PSVPP runs (safe to run again: every step skips what exists).
#
#   scripts/server/setup_server.sh
#
# Installs: build tools + tmux, Rust 1.82.0 (the version the Mac builds with), a Python 3.12 virtualenv with the pinned
# packages of scripts/server/requirements-server.txt, and builds the Rust extension (`maturin develop --release`).
# Needs sudo for apt only. Takes about 10 minutes, most of it the Rust build.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${PSVPP_VENV:-$HOME/venv312}"
RUST_VERSION="1.82.0"
step() { printf '\n== %s  (%s)\n' "$*" "$(date +%H:%M:%S)"; }

step "apt packages"
sudo DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get install -y -qq \
  build-essential pkg-config python3-venv python3-dev tmux rsync git curl htop sysstat zstd

step "Rust $RUST_VERSION"
if [ ! -x "$HOME/.cargo/bin/rustup" ]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$RUST_VERSION"
fi
# shellcheck disable=SC1091
. "$HOME/.cargo/env"
rustup toolchain install "$RUST_VERSION" --profile minimal >/dev/null
rustup default "$RUST_VERSION" >/dev/null
rustc --version

step "Python virtualenv $VENV"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip wheel
"$VENV/bin/pip" install -q --index-url https://download.pytorch.org/whl/cpu torch==2.2.2
"$VENV/bin/pip" install -q -r "$REPO/scripts/server/requirements-server.txt"
"$VENV/bin/pip" install -q --no-deps stable_baselines3==2.7.0

step "Rust extension"
# shellcheck disable=SC1091
. "$REPO/scripts/server/env.sh"
( cd "$REPO/rust_alns" && maturin develop --release )

step "check"
python - <<'EOF'
import platform, torch, numpy, pandas, gymnasium, stable_baselines3 as sb3, rust_alns_py
print("python", platform.python_version(), "| numpy", numpy.__version__, "| pandas", pandas.__version__)
print("torch", torch.__version__, "| gymnasium", gymnasium.__version__, "| sb3", sb3.__version__, "| torch threads", torch.get_num_threads())
print("engine default fuel price", rust_alns_py.fuel_price_nok_per_tonne(), "| default start temperature", rust_alns_py.default_initial_temperature())
EOF
echo "physical cores to pin to: $("$REPO/scripts/server/cpu_layout.sh")"
step "setup finished"
