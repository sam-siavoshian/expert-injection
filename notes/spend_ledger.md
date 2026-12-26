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
| 10:43 onward | stage 3 and its addenda, feature extraction for 17 networks, ten paper builds | rest of the totals below |

Final totals, all jobs finished (25 Dec 2026, `REGION=<region> study/aws/sm.sh cost`):

| where | $ |
| --- | --- |
| SageMaker training jobs, us-east-1 | 221.93 |
| SageMaker training jobs, us-east-2 | 82.04 |
| SageMaker training jobs, us-west-2 | 60.62 |
| EC2 CPU pilot | 4.50 |
| S3 storage and transfer between regions (estimate) | 4 |
| **all** | **about 373** |

Of this, $334 was the registered stage and its first addenda.  After the first referee round, blocks M and N
(20 runs: other random draws, narrow experts with a trained reader) cost $39.37 on ml.g6e.xlarge ($2.61/h) and
ml.g6e.2xlarge ($2.80/h), and nine more paper builds about $0.40.

The registered stop rule was $400 and the cap $500.  Nothing is running in any of the three regions.

What still costs money: three buckets, `bridge-study-731461375428-us-east-1`, `-us-east-2` and `-us-west-2`
(about 76, 71 and 71 GB of features, models and job outputs), about $0.17 per day together.  The copies in
us-east-2 and us-west-2 are not needed any more.  Deleting the buckets, the role `bridge-study-sagemaker` and
its inline policies ends all cost; every result the paper uses is committed under `results/study/`.

After the second referee round one more paper build ran (`bridge-paper-20`, ml.m5.2xlarge at $0.46/h, 230 billable
seconds, about $0.03); the total stays about $373.  No training run was added.

After the second referee round, block O (26 Dec 2026, 00:25 to 01:45 UTC; tasks in three experts' own domains,
51 runs in ten jobs, one of which failed on its last arm for lack of GPU memory and was rerun for that arm) cost
$13.54: 11,149 billed seconds on ml.g6e.xlarge ($2.61/h, $8.08) and 7,020 on ml.g6e.2xlarge ($2.80/h, $5.46),
under the $20 the registration allowed.  Features for the block were extracted on a laptop.  Total with this block
and its paper builds: about $387, below the stop rule of $400.  Nothing is running in any of the three regions.

Two paper builds followed block O (`bridge-paper-21`, `bridge-paper-22`, ml.m5.2xlarge at $0.46/h, about $0.03 each).

After the third referee round, block P (26 Dec 2026, 02:20 to 03:17 UTC; the text arm's rounded probabilities as a
vector, six runs in six jobs, none failed) cost $8.41: 9,839 billed seconds on ml.g6e.xlarge ($2.61/h, $7.14) for
the three captioning runs with adapters and 1,630 on ml.g6e.2xlarge ($2.80/h, $1.27) for the three own-domain runs,
under the $10 the registration allowed.  Total with this block: about $396, below the stop rule of $400.  Nothing
is running in any of the three regions.  No further GPU run fits under the stop rule.

One paper build followed block P (`bridge-paper-23`, ml.m5.2xlarge at $0.46/h, 239 billed seconds, about $0.03).

EC2 GPU quota: zero in every region; the requests for G-family vCPUs were never needed.

After the fourth referee round, block Q (26 Dec 2026, 04:52 to 05:10 UTC; a sentence that prints logits, three own-domain
runs in three jobs, none failed) cost $1.84: 2,534 billed seconds on ml.g6e.xlarge ($2.61/h), under the $3 the registration
allowed.  The read-out before it took six CPU jobs on ml.m5.2xlarge ($0.46/h), three of which failed on an import: $0.22.
`sm.sh cost` now gives $230.37, $90.27 and $68.08 for the three regions; with the EC2 pilot ($4.50) and storage and
transfer (about $4) the total is about $397, below the stop rule of $400.  Nothing is running in any of the three regions.
Two paper builds follow (`bridge-paper-24` and `bridge-paper-25`, ml.m5.2xlarge, about $0.03 each).

New question, own limit of $30 (`study/REGISTERED_seedleak.md`): job `seedleak-1`, 1,289 billed seconds on ml.g6e.xlarge
($2.61/h), $0.93.  Total about $398 of the $500 cap.  Nothing is running.
