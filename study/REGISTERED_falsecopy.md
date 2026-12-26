# Registered before the run: do copy detectors accuse strangers whose LoRA adapters share a default seed?

26 Dec 2026.  Follows `REGISTERED_seedleak.md`.  No cloud cost: small range reads of public files, a few minutes of CPU.

**Why.**  LoRA-Hash (ICME 2026) is a published detector meant for upload platforms.  It hashes the update B x A and gives
a false-alarm rate below 1e-6 by assuming that unrelated adapters are independent.  Its main text never mentions seeds.
Adapters by strangers who kept the same default seed are not independent in A.  Nobody we found has tested this.

**Data.**  Up to 100 listed adapters for each of the eight base listings used before; q_proj and v_proj (A and B) at
layers 0, 10 and 20.  Authors and adapters are hashed; totals only.  Pairs: different authors, same shapes, same rank.
*Same-seed* pair: both first-layer starts are named as the same seed.  *Different-seed* pair: both named, seeds differ, or
exactly one is named.  Pairs whose B matrices nearly agree (cosine above 0.9) are possible real copies and are counted apart.

**Detectors.**  (a) cosine of the published numbers, A and B joined; (b) cosine of the update B x A; (c) LoRA-Hash as
written, reimplemented (no code found; the hash length is not in the main text, so 128 and 1024 bits are both run, on six
modules instead of all); (d) overlap of the input subspaces.  Threshold of each: the value that flags 0.1% of
different-seed pairs, as LoRA-Hash itself calibrates on unrelated adapters.  Check that the detectors work: copies made
with 5% noise, half the small numbers cut, or the rank halved must be caught at least 90% of the time by (b) and (c).

**Predictions**: share of same-seed strangers accused.
1. (a) at least 90%.  2. (d) at least 90%.  3. (b) between 5% and 50%.  4. (c) below 5%: its extremes follow the rows of
B, which strangers do not share.
5. Where (b) accuses, swapping the shared start for a random one in the first layer removes at least 80% of accusations.

**Decision rule, fixed now.**  If (c), the real published tool, accuses at least 20% of same-seed strangers, this becomes
the main line of work.  If it accuses under 5%, it is a short note next to the seed survey and we stop.  In between: the
real tool is partly fooled; report it and look for the condition before spending anything.
