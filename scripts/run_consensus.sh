#!/bin/bash
# Policy consensus for one seed (results/hard_scenario/bench_v2/README.md, section 15 A): fits the router on the three
# single-sensor experts of that seed, then evaluates the composed policy with the router and with equal weights on
# TEST_SETS. The experts are the plain runs <level>_<rgb | depth | thermal>_<n>demos_imagenet_s<seed>, which must
# have finished.
#   bash scripts/run_consensus.sh <level> <n_demos> <seed>         e.g.  bash scripts/run_consensus.sh V2b_place 700 42
# Results: results/hard_scenario/<GROUP>/<level>_rgbdt_<n>demos_consensus_s<seed>/ (router) and
# ..._consensus_equal_s<seed>/ (equal weights), each with <test set>/eval_log.json and episodes.json; the router's
# log (loss and mean weights per epoch) is next to them. Steps that are done are skipped when the command is repeated.
# Knobs (environment), as scripts/run_experiment.sh: GROUP (v2), RUNS_DIR (data/runs), GPU (0), NENVS (10), NEVAL (660),
# TEST_SETS ("j_cells11 k_cells11_heldout"), ZARR (results/data/sim_demos_<level>_<n>.zarr), ROUTER_EXTRA (more
# options of policy/train_consensus.py).
set -e
LEVEL=$1; NDEMOS=$2; SEED=$3
[ -n "$SEED" ] || { echo "usage: bash scripts/run_consensus.sh <level> <n_demos> <seed>"; exit 1; }
GROUP=${GROUP:-v2}; RUNS_DIR=${RUNS_DIR:-data/runs}; GPU=${GPU:-0}; NENVS=${NENVS:-10}; NEVAL=${NEVAL:-660}
TEST_SETS=${TEST_SETS:-"j_cells11 k_cells11_heldout"}; DP_ROOT=${DP_ROOT:-../diffusion_policy}
ZARR=${ZARR:-results/data/sim_demos_${LEVEL}_${NDEMOS}.zarr}
export PYTHONPATH=$PWD:$PWD/sim:$DP_ROOT:$PYTHONPATH MUJOCO_GL=${MUJOCO_GL:-egl} WANDB_MODE=${WANDB_MODE:-offline}

EXPERTS=""
for v in rgb depth thermal; do
    f=$RUNS_DIR/${LEVEL}_${v}_${NDEMOS}demos_imagenet_s${SEED}/checkpoints/latest.ckpt
    [ -f $f ] || { echo "no expert checkpoint $f"; exit 1; }
    EXPERTS="$EXPERTS -c $f"
done
NAME=${LEVEL}_rgbdt_${NDEMOS}demos_consensus_s${SEED}
RUN=$RUNS_DIR/$NAME
OUT=results/hard_scenario/$GROUP/$NAME
OUT_EQ=results/hard_scenario/$GROUP/${LEVEL}_rgbdt_${NDEMOS}demos_consensus_equal_s${SEED}
SETS=$(for t in $TEST_SETS; do echo --test_set $t; done)
mkdir -p $RUN $OUT $OUT_EQ

if [ ! -f $RUN/router.pt ]; then
    echo "[$(date +%H:%M)] $NAME: fitting the router -> $RUN (log $RUN.log)"
    CUDA_VISIBLE_DEVICES=$GPU python policy/train_consensus.py $EXPERTS --zarr $ZARR -o $RUN --seed $SEED ${ROUTER_EXTRA:-} \
        > $RUN.log 2>&1
fi
cp $RUN/router_log.json $OUT/router_log.json
if [ ! -f $OUT/${TEST_SETS##* }/eval_log.json ]; then
    echo "[$(date +%H:%M)] $NAME: evaluating with the router on $TEST_SETS, $NEVAL episodes each (log $RUN.eval.log)"
    CUDA_VISIBLE_DEVICES=$GPU python policy/eval_consensus.py --router $RUN/router.pt -o $OUT --level $LEVEL \
        --n_test $NEVAL --n_envs $NENVS $SETS --save_w > $RUN.eval.log 2>&1
fi
if [ ! -f $OUT_EQ/${TEST_SETS##* }/eval_log.json ]; then
    echo "[$(date +%H:%M)] $NAME: evaluating with equal weights (log $RUN.equal.eval.log)"
    CUDA_VISIBLE_DEVICES=$GPU python policy/eval_consensus.py $EXPERTS --equal -o $OUT_EQ --level $LEVEL \
        --n_test $NEVAL --n_envs $NENVS $SETS > $RUN.equal.eval.log 2>&1
fi
echo "[$(date +%H:%M)] $NAME: done -> $OUT, $OUT_EQ"
