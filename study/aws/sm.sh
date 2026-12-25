#!/usr/bin/env bash
# Runs on the laptop: the study as SageMaker training jobs, for accounts whose EC2 GPU quota is zero.
# A job is billed per second while it runs and the service stops it at its time limit.
#
#   study/aws/sm.sh init                               private bucket and a role that can touch only that bucket
#                                                      (once per REGION: each region has its own bucket and policy)
#   study/aws/sm.sh submit <job> <script> [KEY=VAL..]  start run_<script>; extra KEY=VAL go to its environment
#   study/aws/sm.sh status [job]                       state, seconds billed
#   study/aws/sm.sh logs <job> [since]                 the job's output (default: last 10 minutes)
#   study/aws/sm.sh pull <group> [dir]                 copy saved results from the bucket (features excluded)
#   study/aws/sm.sh cost                                seconds billed and dollars, per job and in total
#   study/aws/sm.sh stop <job>
#
# Environment: REGION (us-east-1), TYPE (ml.g6e.xlarge), MAX_HOURS (8), GROUP (name of the saved directory in the
# bucket; jobs with the same GROUP share results and resume points; default: the job name), FEATS_FROM (GROUP of
# an earlier extraction whose features the job should read), HF_FROM (GROUP of an earlier run_models.sh job whose
# stored models the job should read instead of downloading them).
set -euo pipefail

REGION="${REGION:-us-east-1}"
TYPE="${TYPE:-ml.g6e.xlarge}"
MAX_HOURS="${MAX_HOURS:-8}"
NAME="bridge-study"
IMAGE="763104351884.dkr.ecr.$REGION.amazonaws.com/pytorch-training:2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="$NAME-$ACCOUNT-$REGION"
ROLE_ARN="arn:aws:iam::$ACCOUNT:role/$NAME-sagemaker"

case "${1:-}" in
  init)
    if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
      if [ "$REGION" = "us-east-1" ]; then aws s3api create-bucket --bucket "$BUCKET" >/dev/null
      else aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration "LocationConstraint=$REGION" >/dev/null; fi
    fi
    aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
      BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
    aws s3api put-bucket-tagging --bucket "$BUCKET" --tagging "TagSet=[{Key=study,Value=$NAME}]"
    aws s3api put-bucket-policy --bucket "$BUCKET" --policy "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Sid\":\"TlsOnly\",\"Effect\":\"Deny\",\"Principal\":\"*\",\"Action\":\"s3:*\",\"Resource\":[\"arn:aws:s3:::$BUCKET\",\"arn:aws:s3:::$BUCKET/*\"],\"Condition\":{\"Bool\":{\"aws:SecureTransport\":\"false\"}}}]}"
    if ! aws iam get-role --role-name "$NAME-sagemaker" >/dev/null 2>&1; then
      aws iam create-role --role-name "$NAME-sagemaker" --tags "Key=study,Value=$NAME" \
        --description "Training jobs of the bridge study: one bucket, logs, the AWS PyTorch image" \
        --assume-role-policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Principal\":{\"Service\":\"sagemaker.amazonaws.com\"},\"Action\":\"sts:AssumeRole\",\"Condition\":{\"StringEquals\":{\"aws:SourceAccount\":\"$ACCOUNT\"}}}]}" >/dev/null
    fi
    aws iam put-role-policy --role-name "$NAME-sagemaker" --policy-name "$NAME-$REGION" --policy-document "{
      \"Version\":\"2012-10-17\",\"Statement\":[
       {\"Effect\":\"Allow\",\"Action\":[\"s3:ListBucket\",\"s3:GetBucketLocation\"],\"Resource\":\"arn:aws:s3:::$BUCKET\"},
       {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\",\"s3:DeleteObject\",\"s3:AbortMultipartUpload\"],\"Resource\":\"arn:aws:s3:::$BUCKET/*\"},
       {\"Effect\":\"Allow\",\"Action\":[\"logs:CreateLogGroup\",\"logs:CreateLogStream\",\"logs:PutLogEvents\",\"logs:DescribeLogStreams\"],\"Resource\":\"arn:aws:logs:$REGION:$ACCOUNT:log-group:/aws/sagemaker/*\"},
       {\"Effect\":\"Allow\",\"Action\":\"cloudwatch:PutMetricData\",\"Resource\":\"*\",\"Condition\":{\"StringLike\":{\"cloudwatch:namespace\":\"/aws/sagemaker/*\"}}},
       {\"Effect\":\"Allow\",\"Action\":\"ecr:GetAuthorizationToken\",\"Resource\":\"*\"},
       {\"Effect\":\"Allow\",\"Action\":[\"ecr:BatchCheckLayerAvailability\",\"ecr:GetDownloadUrlForLayer\",\"ecr:BatchGetImage\"],\"Resource\":\"arn:aws:ecr:$REGION:763104351884:repository/pytorch-training\"}]}"
    echo "bucket $BUCKET, role $ROLE_ARN"
    ;;
  submit)
    JOB="${2:?job name}"; SCRIPT="run_${3:?script (extract, gate, ...)}.sh"; shift 3
    [ -f "$ROOT/study/aws/$SCRIPT" ] || { echo "no such script: $SCRIPT" >&2; exit 1; }
    GROUP="${GROUP:-$JOB}"
    [ -z "$(git -C "$ROOT" status --porcelain -- study paper)" ] || { echo "commit the changes under study/ and paper/ first: the job records the commit it ran" >&2; exit 1; }
    COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
    TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
    git -C "$ROOT" archive --format=tar.gz -o "$TMP/study.tar.gz" HEAD study paper
    aws s3 cp --quiet "$TMP/study.tar.gz" "s3://$BUCKET/code/$JOB/study.tar.gz"
    python3 - "$JOB" "$SCRIPT" "$GROUP" "$COMMIT" "$BUCKET" "$ROLE_ARN" "$IMAGE" "$TYPE" "$MAX_HOURS" "${FEATS_FROM:-}" "${HF_FROM:-}" "$NAME" "$@" > "$TMP/job.json" <<'PY'
import json, sys
job, script, group, commit, bucket, role, image, itype, hours, feats_from, hf_from, name, *extra = sys.argv[1:]
env = {"SCRIPT": script, "RUN_NAME": "runs", "STUDY_COMMIT": commit}
for kv in extra:
    k, _, v = kv.partition("=")
    env[k] = v
def channel(name, uri):
    return {"ChannelName": name, "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": uri, "S3DataDistributionType": "FullyReplicated"}}}
channels = [channel("code", f"s3://{bucket}/code/{job}/")]
if feats_from:
    channels.append(channel("feats", f"s3://{bucket}/saved/{feats_from}/feats/"))
if hf_from:
    channels.append(channel("hf", f"s3://{bucket}/saved/{hf_from}/hf/"))
start = "mkdir -p /opt/ml/work && tar -xzf /opt/ml/input/data/code/study.tar.gz -C /opt/ml/work && exec bash /opt/ml/work/study/aws/sm_entry.sh"
print(json.dumps({
    "TrainingJobName": job,
    "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File", "ContainerEntrypoint": ["bash", "-c"], "ContainerArguments": [start]},
    "RoleArn": role,
    "InputDataConfig": channels,
    "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/output/"},
    "ResourceConfig": {"InstanceType": itype, "InstanceCount": 1, "VolumeSizeInGB": 200},
    "StoppingCondition": {"MaxRuntimeInSeconds": int(float(hours) * 3600)},
    "CheckpointConfig": {"S3Uri": f"s3://{bucket}/saved/{group}/", "LocalPath": "/opt/ml/checkpoints"},
    "Environment": env,
    "Tags": [{"Key": "study", "Value": name}],
}))
PY
    aws sagemaker create-training-job --cli-input-json "file://$TMP/job.json" --query TrainingJobArn --output text
    echo "$TYPE, stops by itself after $MAX_HOURS h at the latest; saved to s3://$BUCKET/saved/$GROUP/"
    ;;
  status)
    if [ -n "${2:-}" ]; then
      aws sagemaker describe-training-job --training-job-name "$2" \
        --query '[TrainingJobStatus,SecondaryStatus,ResourceConfig.InstanceType,BillableTimeInSeconds,FailureReason]' --output text
    else
      aws sagemaker list-training-jobs --name-contains "bridge" --sort-by CreationTime --sort-order Descending --max-results 20 \
        --query 'TrainingJobSummaries[].[TrainingJobName,TrainingJobStatus,CreationTime,TrainingEndTime]' --output text
    fi
    ;;
  logs)
    aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix "${2:?job name}/" --since "${3:-10m}" --format short
    ;;
  pull)
    GROUP="${2:?group}"; DEST="${3:-$ROOT/results/study/$GROUP}"
    mkdir -p "$DEST"
    aws s3 sync --quiet "s3://$BUCKET/saved/$GROUP/" "$DEST/" --exclude "feats/*" --exclude "hf/*" --exclude "*.pt" --exclude "*/bench/*"
    echo "pulled into $DEST"
    ;;
  cost)
    # Seconds billed so far for every job of the study, priced at the us-east-1 on-demand training rates.
    aws sagemaker list-training-jobs --name-contains "bridge" --max-results 100 --query 'TrainingJobSummaries[].TrainingJobName' --output text \
      | tr '\t' '\n' | while read -r job; do
          aws sagemaker describe-training-job --training-job-name "$job" \
            --query '[TrainingJobName,ResourceConfig.InstanceType,TrainingJobStatus,TrainingStartTime,TrainingEndTime,BillableTimeInSeconds]' --output text
        done | python3 -c '
import sys, datetime
price = {"ml.g6e.xlarge": 2.61, "ml.g6e.2xlarge": 2.80, "ml.g6e.4xlarge": 3.76, "ml.g6e.8xlarge": 5.66, "ml.g6e.12xlarge": 13.12,
         "ml.g5.4xlarge": 2.03, "ml.g5.12xlarge": 7.09, "ml.g7e.2xlarge": 4.2039, "ml.g7e.4xlarge": 4.9977, "ml.m5.2xlarge": 0.461}
total = 0.0
now = datetime.datetime.now(datetime.timezone.utc)
for line in sorted(sys.stdin):
    job, itype, status, start, end, billed = line.rstrip("\n").split("\t")
    if billed == "None":                                  # still running: time since the instance started
        seconds = 0 if start == "None" else (now - datetime.datetime.fromisoformat(start)).total_seconds()
    else:
        seconds = float(billed)
    cost = seconds / 3600 * price[itype]
    total += cost
    print(f"{job:28s} {itype:16s} {status:11s} {seconds:7.0f} s  ${cost:6.2f}")
print(f"total ${total:.2f}")
'
    ;;
  stop)
    aws sagemaker stop-training-job --training-job-name "${2:?job name}"
    ;;
  *)
    sed -n '2,16p' "$0"; exit 1
    ;;
esac
