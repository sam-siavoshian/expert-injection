#!/usr/bin/env bash
# First thing run INSIDE a SageMaker training container (study/aws/sm.sh submits the job).  It sets the paths
# the run scripts expect and hands over to the script named in SCRIPT.  A training job is billed only while it
# runs and is stopped by the service at its time limit, so nothing here powers a machine off.
#
#   /opt/ml/checkpoints   copied to the bucket while the job runs, and back again if a job with the same
#                         group restarts, so results and resume points survive the job
#   /opt/ml/input/data/feats   stored features, when the job was submitted with FEATS_FROM
#   /opt/ml/input/data/hf      stored models, when the job was submitted with HF_FROM
set -euo pipefail

export HOME="${HOME:-/root}" KEEP_ON=1
export WORK=/opt/ml/work
export SCRATCH="${SCRATCH:-/tmp/scratch}"
export SAVED=/opt/ml/checkpoints
unset LD_LIBRARY_PATH                              # the image's own CUDA libraries shadow the ones the pinned torch wheel brings
chmod 1777 /tmp                                    # the job's scratch disk is mounted there, closed to the user apt runs as
mkdir -p "$SCRATCH" "$SAVED"
if [ -f /opt/ml/input/data/feats/.done ]; then export FEATS=/opt/ml/input/data/feats; else export FEATS="$SCRATCH/feats"; fi
if [ -d /opt/ml/input/data/hf/hub ]; then export HF_HOME=/opt/ml/input/data/hf HF_HUB_OFFLINE=1; fi   # models stored by run_models.sh
# The service renames files in the saved directory while it copies them, so nothing works in there: scripts
# write under RUNS on the scratch disk and copy finished things to KEEP once.
export RUNS="$SCRATCH/${RUN_NAME:?RUN_NAME is not set}" KEEP="$SAVED/$RUN_NAME"

echo "script ${SCRIPT:?SCRIPT is not set}, runs in $RUNS, kept in $KEEP, features in $FEATS, commit ${STUDY_COMMIT:-unknown}"
df -h /opt/ml /tmp | sed 's/^/disk: /'
case "$SCRIPT" in run_*.sh) ;; *) echo "SCRIPT must be one of the run_*.sh files" >&2; exit 1 ;; esac
exec bash "$WORK/study/aws/$SCRIPT"
