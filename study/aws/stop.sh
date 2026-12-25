#!/usr/bin/env bash
# Stop the study's instance (GPU billing ends, the disk is kept), or remove it for good.
#
#   study/aws/stop.sh              stop
#   study/aws/stop.sh terminate    delete the instance and its disk (copy the results off first)
#   study/aws/stop.sh status       id, type, state, time of the last start, address
set -euo pipefail

REGION="${REGION:-us-east-1}"
NAME="bridge-study"
TAG="${TAG:-$NAME}"                      # which of the study's instances
aws() { command aws --region "$REGION" --output text "$@"; }

ID="$(aws ec2 describe-instances --filters Name=tag:study,Values="$TAG" Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId')"
[ -n "$ID" ] || { echo "no study instance exists"; exit 0; }

case "${1:-stop}" in
  status)
    aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].[InstanceId,InstanceType,State.Name,LaunchTime,PublicIpAddress]' ;;
  stop)
    aws ec2 stop-instances --instance-ids "$ID" >/dev/null
    aws ec2 wait instance-stopped --instance-ids "$ID"
    echo "$ID stopped" ;;
  terminate)
    aws ec2 terminate-instances --instance-ids "$ID" >/dev/null
    aws ec2 wait instance-terminated --instance-ids "$ID"
    echo "$ID terminated; its disk is deleted" ;;
  *) echo "usage: $0 [stop|terminate|status]" >&2; exit 2 ;;
esac
