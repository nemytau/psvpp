#!/usr/bin/env bash
# Copy the working tree of this repo (sources only) to a server. Run on the Mac:
#
#   PSVPP_SSH_KEY=~/.ssh/hetzner_psvpp scripts/server/deploy.sh psvpp@<ip>            # sources
#   PSVPP_SSH_KEY=~/.ssh/hetzner_psvpp scripts/server/deploy.sh psvpp@<ip> --data     # + the data/ folder (follows the symlink)
#
# Sends what git knows (tracked + untracked-but-not-ignored files, so uncommitted edits go along), without data/logs/output/
# runs/target, logs, status files. Writes GIT_COMMIT on the server (commit + uncommitted changes) for scripts/server/provenance.sh.
# Never touches output/, logs/, runs/ on the server, so results there survive a re-deploy.
set -euo pipefail

HOST="${1:?usage: deploy.sh user@host [--data]}"
WITH_DATA="${2:-}"
cd "$(git rev-parse --show-toplevel)"

SSH=(ssh -o BatchMode=yes)
[ -n "${PSVPP_SSH_KEY:-}" ] && SSH+=(-i "$PSVPP_SSH_KEY")
RSYNC_SSH="${SSH[*]}"

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
git ls-files -c -o --exclude-standard -z \
  | grep -z -v -E '^(data|logs|output|runs|target|rust_alns/target|archives|__pycache__)(/|$)' \
  | grep -z -v -E '(\.log|\.pyc)$' \
  | grep -z -v -E '^[A-Z0-9_]+_STATUS\.md$' > "$TMP/files"

{
  echo "commit: $(git rev-parse HEAD) ($(git rev-parse --abbrev-ref HEAD))"
  echo "deployed: $(date -Iseconds)"
  echo "uncommitted changes:"; git status --short | grep -v -E '^\?\? (data|logs|output|runs)$' || echo "  none"
} > "$TMP/GIT_COMMIT"

rsync -a --from0 --files-from="$TMP/files" -e "$RSYNC_SSH" ./ "$HOST:psvpp/"
rsync -a -e "$RSYNC_SSH" "$TMP/GIT_COMMIT" "$HOST:psvpp/GIT_COMMIT"
echo "sources deployed: $(tr -cd '\0' < "$TMP/files" | wc -c | tr -d ' ') files"

if [ "$WITH_DATA" = "--data" ]; then
  rsync -aL -e "$RSYNC_SSH" data/ "$HOST:psvpp/data/"
  echo "data deployed"
fi
