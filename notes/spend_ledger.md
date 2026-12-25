# AWS spend ledger for the bridge study (hard cap $500, storage included)

Prices are us-east-1 on-demand list prices.  Hours are from launch to stop, rounded up.  Storage is gp3 at
$0.08 per GB-month, charged while the volume exists, also when the instance is stopped.

| date (UTC) | instance | type | $/h | hours | compute $ | what ran |
| --- | --- | --- | --- | --- | --- | --- |
| 25 Dec 2026, 07:21 to (running) | i-0942b9e1306ba0479 | c8i.24xlarge | 4.498 | | | 0.6B CPU pilot, validation split only |

Storage: one 150 GB gp3 volume per instance, about $0.40 per day each until terminated.

Running total: filled in when the instance stops.

GPU quota: zero in every region at the start.  Requests open for 8 G-family vCPUs in us-east-1 and us-west-2
and for three SageMaker training instance types.  No GPU spend so far.
