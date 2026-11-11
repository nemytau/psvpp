# Environment of a server run. Use:   . scripts/server/env.sh
# (sourced, not executed: it activates the virtualenv and exports the interpreter the experiment scripts use)

export PSVPP_VENV="${PSVPP_VENV:-$HOME/venv312}"
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
. "$PSVPP_VENV/bin/activate"

# the experiment scripts start their tasks with this interpreter (scripts/run_exp8_rerun.py: PY)
export PSVPP_PYTHON="$PSVPP_VENV/bin/python"
export PYO3_PYTHON="$PSVPP_VENV/bin/python"

# one busy thread per process: the CPU-time budgets assume single-threaded tasks
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
