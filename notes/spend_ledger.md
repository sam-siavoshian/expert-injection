# AWS spend ledger for the bridge study (hard cap $500, storage included)

Prices are us-east-1 on-demand list prices.  Hours are from launch to stop, rounded up.  Storage is gp3 at
$0.08 per GB-month, charged while the volume exists, also when the instance is stopped.

| date (UTC) | instance | type | $/h | hours | compute $ | what ran |
| --- | --- | --- | --- | --- | --- | --- |
| 25 Dec 2026, 07:21 to 08:21 | i-0942b9e1306ba0479 (EC2, terminated) | c8i.24xlarge | 4.498 | 1.0 | 4.50 | CPU pilot: setup, speed tests, part of feature extraction; cancelled when GPU jobs became possible |

SageMaker training jobs are billed per second of run time.  `study/aws/sm.sh cost` lists every job with its
billed seconds and cost (us-east-1 on-demand training prices per hour: ml.g6e.xlarge 2.61, ml.g6e.2xlarge 2.80,
ml.g6e.4xlarge 3.76, ml.g6e.8xlarge 5.66, ml.g6e.12xlarge 13.12, ml.m5.2xlarge 0.46).

| when (UTC, 25 Dec 2026) | what | $ |
| --- | --- | --- |
| 07:58 to 08:50 | three extraction attempts (two failed early), model store | 1.91 |
| 09:00 to 10:39 | the registered gate: speed job, five arms in four jobs (one out-of-memory failure) | 10.34 |
| 10:43 onward | stage 3, see `sm.sh cost` | running |

Total at 11:05 UTC: EC2 4.50 + training jobs 21.00 = $25.50.

Storage: the bucket holds features and models (about 45 GB, $0.03 per day).  No EC2 volume remains.

EC2 GPU quota: zero in every region; requests for 8 G-family vCPUs in us-east-1 and us-west-2 are still open and
are no longer needed for the study.
