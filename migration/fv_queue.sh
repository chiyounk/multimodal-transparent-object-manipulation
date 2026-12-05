#!/bin/bash
# Queue runner for runs that share GPUs 0, 1 and 3 with the cue_gate queue of the grid-bench worktree
# (data/runs/cg_queue.sh there). One run per GPU, three runs at once over both queues.
# Queue: data/runs/fv_queue.txt, read at every poll, so lines can be added or reordered while this runs.
# One job per line, four fields separated by "|":
#   NAME | DIR | RESULT | COMMAND
# NAME     run name; a job is started once (marker data/runs/fv_started/NAME = "GPU PID") and never retried: a
#          resumed Diffusion Policy run would train past epoch 100
# DIR      directory the command is run in
# RESULT   file (relative to DIR) that exists once the run has finished
# COMMAND  run with bash -c; GPU and MUJOCO_EGL_DEVICE_ID are exported for it
# A GPU of data/runs/fv_gpus.txt ("0 1 3") is free when no run of this queue is alive on it, no run of the cue_gate
# queue is on it (its marker, until that queue logs "done" or "FAILED" for it) and nvidia-smi lists no compute
# process on it. Nothing is started while the cue_gate queue has a line it has not started (those go first), with
# data/runs/fv_cap.txt (3) runs alive over both queues, with less than 30 GB of RAM or 40 GB of disk free.
# Ends when every line has been started and none of its runs is alive, or when data/runs/fv_stop exists (running
# jobs are left alone); data/runs/fv_keep keeps it waiting for new lines.
#   setsid nohup bash data/runs/fv_queue.sh >> data/runs/fv_queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")/../.." || exit 1
set -f
export PATH=$HOME/miniconda3/envs/transparent-dp/bin:$PATH
EGL_OF=(3 2 0 1)   # EGL numbers the GPUs differently from CUDA here (EGL 0,1,2,3 = GPU 2,3,1,0)
Q=data/runs/fv_queue.txt; ST=data/runs/fv_started; POLL=${POLL:-60}
CG=${CG:-$HOME/Projects/grid-bench-worktree}      # the worktree of the cue_gate queue
mkdir -p $ST
ROOT=$PWD
log() { echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M KST')] $*"; }
num() { local v; v=$(tr -dc 0-9 < data/runs/$1 2>/dev/null); echo ${v:-$2}; }
trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; s=${s%"${s##*[![:space:]]}"}; echo "$s"; }
alive() {     # run name -> true while the process started for it is alive
    local pid; pid=$(awk '{print $2}' $ST/$1 2>/dev/null)
    [ -n "$pid" ] && kill -0 $pid 2>/dev/null && tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -qx "FVQ_NAME=$1"
}
cg_busy() {   # -> the GPUs with a run of the cue_gate queue that it has not logged as done or failed
    local f n g
    for n in $(ls $CG/data/runs/cg_started 2>/dev/null); do      # no globbing here (set -f)
        f=$CG/data/runs/cg_started/$n
        [ -f "$f" ] || continue
        g=$(tr -dc 0-9 < $f)
        [ -n "$g" ] || continue
        grep -qE "\] (done $n\$|FAILED $n:)" $CG/data/runs/cg_queue.log 2>/dev/null || echo $g
    done
}
cg_pending() {   # lines of the cue_gate queue not started yet (0 when its runner is not running)
    pgrep -u "$(id -u)" -f '^bash data/runs/cg_queue.sh' > /dev/null || { echo 0; return; }
    local lines marks
    lines=$(grep -cvE '^[[:space:]]*(#|$)' $CG/data/runs/cg_queue.txt 2>/dev/null)
    marks=$(ls $CG/data/runs/cg_started 2>/dev/null | wc -l)
    echo $(( ${lines:-0} > marks ? ${lines:-0} - marks : 0 ))
}
gpu_empty() { [ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -dc 0-9)" ]; }
log "queue runner started"
while [ ! -f data/runs/fv_stop ]; do
    own=(); left=0; todo=()
    while IFS='|' read -r name dir result cmd; do
        name=$(trim "$name"); dir=$(trim "$dir"); result=$(trim "$result"); cmd=$(trim "$cmd")
        [ -n "$name" ] && [ "${name#\#}" = "$name" ] || continue
        if [ -e $ST/$name ]; then
            if alive $name; then own+=("$(awk '{print $1}' $ST/$name)")
            elif [ ! -e $ST/$name.end ]; then
                if [ -f "$dir/$result" ]; then log "done $name"; else log "FAILED $name: no process and no result"; fi
                touch $ST/$name.end
            fi
            continue
        fi
        if [ -f "$dir/$result" ]; then echo "- -" > $ST/$name; touch $ST/$name.end; continue; fi
        left=$((left + 1))
        [ ${#todo[@]} = 0 ] && todo=("$name" "$dir" "$cmd")
    done < $Q
    if [ ${#todo[@]} -gt 0 ]; then
        cgb=($(cg_busy)); busy=" ${own[*]} ${cgb[*]} "
        g=
        for c in $(cat data/runs/fv_gpus.txt 2>/dev/null || echo 0 1 3); do
            [[ "$busy" == *" $c "* ]] && continue
            gpu_empty $c && { g=$c; break; }
        done
        if [ -n "$g" ] && [ "$(cg_pending)" = 0 ] && [ $(( ${#own[@]} + ${#cgb[@]} )) -lt "$(num fv_cap.txt 3)" ] \
           && [ "$(df -BG --output=avail . | tail -n 1 | tr -dc 0-9)" -ge 40 ] \
           && [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 30 ]; then
            name=${todo[0]}; dir=${todo[1]}; cmd=${todo[2]}
            log "start $name on GPU $g (in $dir)"
            if cd "$dir"; then
                FVQ_NAME=$name GPU=$g MUJOCO_EGL_DEVICE_ID=${EGL_OF[$g]} \
                    setsid nohup bash -c "$cmd" >> "$ROOT/data/runs/fv_run_$name.log" 2>&1 < /dev/null &
                pid=$!
                cd "$ROOT"; echo "$g $pid" > $ST/$name
                own+=($g)
            else
                cd "$ROOT"; echo "- -" > $ST/$name
            fi
            left=$((left - 1))
            sleep 30
        fi
    fi
    if [ $left = 0 ] && [ ${#own[@]} = 0 ] && [ ! -f data/runs/fv_keep ]; then log "queue empty, nothing running: exit"; exit 0; fi
    sleep $POLL
done
log "stop file found; exit (running jobs are left alone)"
