#!/usr/bin/env bash
# Talk to the study's instance from the laptop.
#
#   study/aws/remote.sh push                 copy study/ to the instance
#   study/aws/remote.sh start run_gate.sh    push, then start a script from study/aws under nohup
#   study/aws/remote.sh tail                 last lines of the job's log
#   study/aws/remote.sh pull [dir]           copy results back (scores, captions, logs; not weights) into dir (default results/gpu)
#   study/aws/remote.sh ssh [command]
set -euo pipefail

REGION="${REGION:-us-east-1}"
NAME="bridge-study"
TAG="${TAG:-$NAME}"                      # which of the study's instances
KEY="$HOME/.ssh/$NAME.pem"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
IP="$(aws --region "$REGION" --output text ec2 describe-instances --filters Name=tag:study,Values="$TAG" Name=instance-state-name,Values=running --query 'Reservations[].Instances[].PublicIpAddress')"
[ -n "$IP" ] || { echo "the study instance is not running" >&2; exit 1; }
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$HOME/.ssh/known_hosts_$NAME" -o ConnectTimeout=15 "ubuntu@$IP")
RSH="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$HOME/.ssh/known_hosts_$NAME"

push() { "${SSH[@]}" "mkdir -p work"; rsync -az --delete --exclude '__pycache__' -e "$RSH" "$ROOT/study" "ubuntu@$IP:work/"; }

case "${1:-}" in
  push) push ;;
  start)
    script="${2:?which script from study/aws?}"
    case "$script" in *[!A-Za-z0-9_.-]*) echo "bad script name" >&2; exit 2;; esac
    push
    commit="$(git -C "$ROOT" rev-parse HEAD)"
    "${SSH[@]}" "pgrep -f '^bash work/study/aws/run_' >/dev/null && { echo 'a job is already running'; exit 1; }; STUDY_COMMIT=$commit nohup bash work/study/aws/$script > \$HOME/${script%.sh}.log 2>&1 < /dev/null & echo started $script" ;;
  tail) "${SSH[@]}" "tail -n ${2:-25} \$HOME/run_*.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null; uptime" ;;
  pull)
    dest="${2:-$ROOT/results/gpu}"; mkdir -p "$dest"
    rsync -az -e "$RSH" --include '*/' --include '*.json' --include '*.log' --include 'log.txt' --exclude '*' "ubuntu@$IP:runs/" "$dest/"
    rsync -az -e "$RSH" "ubuntu@$IP:run_*.log" "$dest/" ;;
  ssh) shift; "${SSH[@]}" "$@" ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
