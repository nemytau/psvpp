#!/usr/bin/env bash
# Pull the Experiment 12 results from the rented server to the Mac (written 2026-11-13). Run on the Mac with the SSD mounted: data/ logs/ output/ runs/ of the repo are
# symlinks to /Volumes/TimSSD/psvpp/. Resumable, never deletes, keeps overwritten local files as .pre_pull, runs rsync at nice 19 on the server.
#
#   scripts/server/pull_exp12.sh                 # arms v2 and g1: results, models, references, status files, then all logs (about 17 GB for v2 alone)
#   scripts/server/pull_exp12.sh --small         # only the small files (results, models, references, queue and machine logs): minutes
#   scripts/server/pull_exp12.sh --eval-only     # small files + evaluation/reference logs (about 20 GB), no training logs
#   scripts/server/pull_exp12.sh --verify       # dry run: lists what would still be transferred (expect only files of a queue that is still running)
#   ARMS="v2" scripts/server/pull_exp12.sh       # restrict the arms; PSVPP_SERVER=user@host and PSVPP_SSH_KEY override the defaults
#
# Pulls only finished jobs of the given arms (a job still running on the server is skipped if its folder has no results.csv yet is not guaranteed: pull again after the queue ended).
# macOS rsync 2.6.9: the ssh command goes through RSYNC_RSH, and a command takes ONE remote source.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[ -d /Volumes/TimSSD ] || { echo "the SSD is not mounted (/Volumes/TimSSD): data/logs/output/runs are symlinks to it"; exit 1; }
SERVER="${PSVPP_SERVER:-psvpp@77.42.127.252}"
KEY="${PSVPP_SSH_KEY:-$HOME/.ssh/hetzner_psvpp}"
ARMS="${ARMS:-v2 g1}"
# result prefixes of the 2026-11-13 chain (scripts/server/chain_20261113.sh): pilot with 10 restarts, tax sweeps (validation), Exp 11 sampled re-evaluation, controlled action space, baseline seeds
EXTRA_PREFIXES="${EXTRA_PREFIXES-exp12b10 exp12val_sweepS exp12val_sweepM exp11s exp12t exp12tx exp12r43 exp12r44}"   # exp12tx (2026-11-16): the other 40 large instances for the triple models
export RSYNC_RSH="ssh -i $KEY -o BatchMode=yes"
SRV="$SERVER:psvpp"
MODE="${1:-full}"
OPT=(-a --partial --backup --suffix=.pre_pull --rsync-path="nice -n 19 rsync")
[ "$MODE" = "--verify" ] && OPT=(-an --itemize-changes)

out_inc=(); log_inc=(); train_inc=()
for arm in $ARMS; do
  out_inc+=(--include="exp12__${arm}__*/***" --include="exp12x__${arm}__*/***")
  log_inc+=(--include="exp12__${arm}__*__sh*/***" --include="exp12x__${arm}__*/***")
  train_inc+=(--include="exp12__${arm}__*__train/***")
done
for pre in $EXTRA_PREFIXES; do
  out_inc+=(--include="${pre}__*/***" --include="${pre}__QUEUE_MANIFEST*")
  log_inc+=(--include="${pre}__*__sh*/***" --include="${pre}__reference__*/***" --include="${pre}_queue/***")
  train_inc+=(--include="${pre}__*__train/***")
done
out_inc+=(--include='exp12__QUEUE_MANIFEST*' --include='exp12x__QUEUE_MANIFEST*')   # the .prev_<timestamp> copies hold the manifests of the earlier launches
out_inc+=(--include='exp12__control__*/***' --include='exp12x__control__*/***' --include='exp12x__reference__*/***' --include='exp12__QUEUE_MANIFEST.json' --include='exp12x__QUEUE_MANIFEST.json')
log_inc+=(--include='exp12__control__*/***' --include='exp12_queue/***' --include='exp12x_queue/***' --include='exp12_machine/***' --include='exp12more_machine/***'
          --include='runq/***' --include='runq_*_machine/***')

show() { if [ "$MODE" = "--verify" ]; then grep -v '^\.d' || true; else cat; fi; }
echo "== output (results, models, manifests)";  rsync "${OPT[@]}" "${out_inc[@]}" --exclude='*' "$SRV/output/" output/ | show
echo "== runs (reference caches)"
for cache in exp12x_v1 exp12val_v1 $(for pre in $EXTRA_PREFIXES; do case "$pre" in exp12b*|exp12r*) echo "${pre}_v1";; esac; done); do
  mkdir -p "runs/baseline_kisialiou_cache/$cache"
  rsync "${OPT[@]}" "$SRV/runs/baseline_kisialiou_cache/$cache/" "runs/baseline_kisialiou_cache/$cache/" 2>/dev/null | show || true
done
echo "== status files"; for f in EXP12_STATUS.md EXP12X_STATUS.md EXP12T_STATUS.md EXP12TX_STATUS.md; do rsync "${OPT[@]}" "$SRV/$f" "./$f" 2>/dev/null | show || echo "   (no $f on this server)"; done   # a fresh server has only some of them
if [ "$MODE" != "--small" ]; then
  echo "== logs: evaluation, queue and machine logs"; rsync "${OPT[@]}" "${log_inc[@]}" --exclude='*' "$SRV/logs/" logs/ | show
  if [ "$MODE" != "--eval-only" ] && [ -z "${EVAL_ONLY:-}" ]; then   # --eval-only (2026-11-15) or EVAL_ONLY=1 with --verify: everything the analyses need, without the ~27 GB of training logs
    echo "== logs: training logs (about 1 GB per job; the per-step operator logs of the validation sweeps are skipped)"
    rsync "${OPT[@]}" --exclude='exp12val_sweep*__train/operator_usage/***' "${train_inc[@]}" --exclude='*' "$SRV/logs/" logs/ | show
  fi
fi
echo "done $(date +%T)"
