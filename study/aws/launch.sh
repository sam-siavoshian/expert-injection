#!/usr/bin/env bash
# Start (or restart) the one GPU instance of the study and print how to reach it.
#
#   study/aws/launch.sh            start; creates the key, the firewall rule and the instance when missing
#   MAX_HOURS=14 study/aws/launch.sh
#   TAG=bridge-study-cpu TYPE=c8i.24xlarge AMI_PARAM=<ssm parameter of a plain Ubuntu image> study/aws/launch.sh
#                                  a second, CPU-only instance (no GPU quota needed) under its own tag
#
# Cost controls built in:
#   * the instance powers itself off MAX_HOURS after every boot, whatever is running (a dead-man switch);
#   * powering off STOPS the instance (the disk with results is kept, GPU billing ends);
#   * only one instance per tag can exist; a second launch with the same tag reuses it.
# Inbound access is SSH from the caller's current public address only.
set -euo pipefail

REGION="${REGION:-us-east-1}"
TYPE="${TYPE:-g6e.xlarge}"
MAX_HOURS="${MAX_HOURS:-14}"
DISK_GB="${DISK_GB:-150}"
NAME="bridge-study"                      # key pair and firewall group, shared by all the study's instances
TAG="${TAG:-$NAME}"                      # one instance per tag
KEY="$HOME/.ssh/$NAME.pem"
AMI_PARAM="${AMI_PARAM:-/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id}"
case "$TAG" in *[!A-Za-z0-9_-]*|'') echo "bad TAG" >&2; exit 2;; esac
aws() { command aws --region "$REGION" --output text "$@"; }

case "$MAX_HOURS" in ''|*[!0-9]*) echo "MAX_HOURS must be a whole number" >&2; exit 2;; esac

if [ ! -f "$KEY" ]; then
  aws ec2 delete-key-pair --key-name "$NAME" >/dev/null 2>&1 || true
  ( umask 077; aws ec2 create-key-pair --key-name "$NAME" --key-type ed25519 --query KeyMaterial > "$KEY" )
fi

VPC="$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId')"
SG="$(aws ec2 describe-security-groups --filters Name=group-name,Values="$NAME" Name=vpc-id,Values="$VPC" --query 'SecurityGroups[0].GroupId')"
if [ "$SG" = "None" ]; then
  SG="$(aws ec2 create-security-group --group-name "$NAME" --description "SSH to the study instance from one address" --vpc-id "$VPC" --query GroupId)"
fi
MYIP="$(curl -fsS --max-time 10 https://checkip.amazonaws.com)"
# Replace whatever SSH rules exist with one rule for the current address.
OLD="$(aws ec2 describe-security-groups --group-ids "$SG" --query 'SecurityGroups[0].IpPermissions[?FromPort==`22`].IpRanges[].CidrIp')"
for cidr in $OLD; do
  [ "$cidr" = "$MYIP/32" ] || aws ec2 revoke-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$cidr" >/dev/null
done
case " $OLD " in *" $MYIP/32 "*) ;; *) aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MYIP/32" >/dev/null;; esac

# Runs at every boot: mount the instance's own scratch disk and arm the dead-man switch.
USERDATA="$(mktemp)"; trap 'rm -f "$USERDATA"' EXIT
cat > "$USERDATA" <<EOF
Content-Type: multipart/mixed; boundary="//"
MIME-Version: 1.0

--//
Content-Type: text/cloud-config; charset="us-ascii"

#cloud-config
cloud_final_modules:
- [scripts-user, always]

--//
Content-Type: text/x-shellscript; charset="us-ascii"

#!/bin/bash
shutdown -h +$((MAX_HOURS * 60)) "study dead-man switch"
DEV=\$(lsblk -dno NAME,MODEL | awk '/Instance Storage/ {print "/dev/"\$1; exit}')
if [ -n "\$DEV" ] && ! mountpoint -q /scratch; then
  mkfs.ext4 -q -F "\$DEV" && mkdir -p /scratch && mount "\$DEV" /scratch
fi
mkdir -p /scratch && chown ubuntu:ubuntu /scratch          # no instance disk: scratch lives on the root volume
--//--
EOF

ID="$(aws ec2 describe-instances --filters Name=tag:study,Values="$TAG" Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId')"
if [ -z "$ID" ]; then
  AMI="$(aws ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value)"
  ID="$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name "$NAME" --security-group-ids "$SG" \
        --instance-initiated-shutdown-behavior stop --user-data "file://$USERDATA" \
        --metadata-options HttpTokens=required,HttpEndpoint=enabled \
        --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3,DeleteOnTermination=true,Encrypted=true}" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=study,Value=$TAG},{Key=Name,Value=$TAG}]" "ResourceType=volume,Tags=[{Key=study,Value=$TAG}]" \
        --query 'Instances[0].InstanceId')"
  echo "launched $ID ($TYPE, $AMI)"
else
  STATE="$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].State.Name')"
  if [ "$STATE" = "stopping" ]; then aws ec2 wait instance-stopped --instance-ids "$ID"; STATE=stopped; fi
  if [ "$STATE" = "stopped" ]; then
    aws ec2 modify-instance-attribute --instance-id "$ID" --user-data "Value=$(base64 < "$USERDATA" | tr -d '\n')" >/dev/null
    aws ec2 start-instances --instance-ids "$ID" >/dev/null
    echo "restarted $ID"
  else
    echo "$ID is already $STATE"
  fi
fi
aws ec2 wait instance-running --instance-ids "$ID"
IP="$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress')"
echo "instance $ID  address $IP  powers off by itself after $MAX_HOURS h"
echo "ssh -i $KEY ubuntu@$IP    (TAG=$TAG for remote.sh and stop.sh)"
