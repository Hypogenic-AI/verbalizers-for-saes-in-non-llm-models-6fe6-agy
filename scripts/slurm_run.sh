#!/usr/bin/env bash
# Safe DSI Slurm submit + wait + job.json recorder (supports 1 or more scripts in parallel)
# Usage: bash scripts/slurm_run.sh "script1.sbatch::desc1" ["script2.sbatch::desc2" ...]
set -euo pipefail

mkdir -p dsi-slurm-artifacts artifacts results figures logs

declare -a JOB_IDS=()
declare -a SCRIPTS=()
declare -a DESCS=()
declare -a SUBMIT_TIMES=()

for SPEC in "$@"; do
  SCRIPT="${SPEC%%::*}"
  DESC="${SPEC#*::}"
  if [ "$DESC" = "$SCRIPT" ]; then
    DESC="$SCRIPT"
  fi
  JOB_ID=$(sbatch --parsable --hold --chdir="$PWD" "$SCRIPT" | tail -n 1)
  JOB_ID="${JOB_ID%%;*}"
  SUBMITTED_AT_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  JOB_DIR="dsi-slurm-artifacts/$JOB_ID"
  mkdir -p "$JOB_DIR"
  scontrol release "$JOB_ID"
  echo "Submitted job $JOB_ID ($SCRIPT): $DESC"
  JOB_IDS+=("$JOB_ID")
  SCRIPTS+=("$SCRIPT")
  DESCS+=("$DESC")
  SUBMIT_TIMES+=("$SUBMITTED_AT_UTC")
done

# Wait politely until all submitted jobs finish
JOB_CSV=$(IFS=,; echo "${JOB_IDS[*]}")
while true; do
  STATES=$(squeue -h -j "$JOB_CSV" -o "%i:%T" 2>/dev/null | paste -sd" " - || true)
  [ -z "$STATES" ] && break
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) active: $STATES"
  sleep 20
done

sleep 5
ANY_FAILED=0
for i in "${!JOB_IDS[@]}"; do
  JOB_ID="${JOB_IDS[$i]}"
  SCRIPT="${SCRIPTS[$i]}"
  DESC="${DESCS[$i]}"
  SUBMITTED_AT_UTC="${SUBMIT_TIMES[$i]}"
  JOB_DIR="dsi-slurm-artifacts/$JOB_ID"
  LINE=$(sacct -j "$JOB_ID" --format=State,ExitCode -P -n 2>/dev/null | head -n 1 || true)
  SLURM_STATE=$(printf '%s' "$LINE" | cut -d"|" -f1)
  EXIT_CODE=$(printf '%s' "$LINE" | cut -d"|" -f2)
  SLURM_STATE="${SLURM_STATE:-UNKNOWN}"
  EXIT_CODE="${EXIT_CODE:-unknown}"
  case "$SLURM_STATE" in
    COMPLETED) STATUS="completed" ;;
    CANCELLED*) STATUS="cancelled"; ANY_FAILED=1 ;;
    TIMEOUT*) STATUS="timeout"; ANY_FAILED=1 ;;
    PREEMPTED*) STATUS="preempted"; ANY_FAILED=1 ;;
    FAILED|NODE_FAIL|OUT_OF_MEMORY) STATUS="failed"; ANY_FAILED=1 ;;
    *) STATUS="unknown"; ANY_FAILED=1 ;;
  esac
  cat > "$JOB_DIR/job.json" <<EOF
{
  "job_id": "$JOB_ID",
  "status": "$STATUS",
  "slurm_state": "$SLURM_STATE",
  "exit_code": "$EXIT_CODE",
  "script": "$SCRIPT",
  "description": "$DESC",
  "submitted_at_utc": "$SUBMITTED_AT_UTC",
  "recorded_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
  echo "=== Job $JOB_ID ($SCRIPT): status=$STATUS slurm_state=$SLURM_STATE exit_code=$EXIT_CODE ==="
  echo "--- stdout (tail 60) ---"
  tail -n 60 "$JOB_DIR"/*.out 2>/dev/null || true
  echo "--- stderr (tail 40) ---"
  tail -n 40 "$JOB_DIR"/*.err 2>/dev/null || true
done

exit "$ANY_FAILED"
