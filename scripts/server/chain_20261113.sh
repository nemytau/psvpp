#!/usr/bin/env bash
# The chain queued on 2026-11-13 behind the g1 test run (tmux session exp12): it starts by itself when that session has ended and the machine is idle
# (scripts/server/wait_then_runq.sh -> launch_exp11.sh runq all ...). Run ON THE SERVER:   tmux new-session -d -s waitchain "bash $HOME/psvpp/scripts/server/chain_20261113.sh"
# Queues, in this order (each is resumable; a failing one does not stop the next):
#   1. pilot: Kisialiou reference with 10 restarts instead of 5 (budget sensitivity), small; g1 and v2 models (3 seeds) and the fcr>reloc control evaluated against it
#   2. tax sweep, validation, small: g1 (tax 3e-3) and 1e-3, 3e-4, 1e-4, 3e-5, 0 per ms, plus a late bonus (10) at tax 3e-3 and 3e-4; 2 seeds, 1M steps, sampled evaluation
#   3. tax sweep, validation, medium: g1, 1e-4, 3e-4, 3e-5, 0, 3e-4 + late bonus; 1 seed (medium validation references are computed first)
#   4. g1 on the test set: seeds 45,46 small/medium and 43,44 large (3 seeds large), then the other 40 large instances for every large g1 model
#   5. Experiment 11's trained models evaluated again with SAMPLED actions (small, medium, the 10 original large instances)
#   6. controlled action-space comparison: op_triple_v2 (Experiment 11's space) under the Experiment 12 package, g1 reward, 3 seeds, small and medium
#   7. two more evaluation seeds (43, 44) of the Kisialiou and adaptive baselines on all 50/50/50 test instances
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec bash scripts/server/wait_then_runq.sh exp12 all \
  --exp12 --reference-restarts 10 --arms g1,v2 --train-seeds 42,43,44 --sizes small --sampled-eval \
  --then --exp12 --validation sweepS --arms g1,tx1e3,tx3e4,tx1e4,tx3e5,tx0,lb3e3,lb3e4 --train-seeds 42,43 --sizes small --train-timesteps 1000000 --sampled-eval \
  --then --exp12 --validation sweepM --arms g1,tx1e4,tx3e4,tx3e5,tx0,lb3e4 --train-seeds 42 --sizes medium --train-timesteps 1000000 --sampled-eval \
  --then --exp12 --arms g1 --train-seeds 42,43,44,45,46 --large-train-seeds 42,43,44 --sizes small,medium,large --sampled-eval \
  --then --exp12 --extra-large --arms g1 --large-train-seeds 42,43,44 --sampled-eval \
  --then --exp11 --sampled-reeval --no-controls \
  --then --exp12 --action-space op_triple_v2 --arms g1 --train-seeds 42,43,44 --sizes small,medium --sampled-eval \
  --then --exp12 --baseline-seed 43 \
  --then --exp12 --baseline-seed 44
