# Gate experiment: does Maia-1900's hidden state read puzzle properties better than everything non-hidden?

Registered 2026-12-25 (UTC), BEFORE any reader was fitted or any reader result seen.
What had been looked at before writing this: the schema and row count of the cached puzzle file, label
marginals only (theme frequencies, rating / rating-deviation / play-count percentiles), the repository's
loader code (graft/chess_public.py, experiments/47_chess_read_controls.py), and CPU speed benchmarks on
random matrices and on the starting position.  An earlier quick check in this session used ~3k puzzles
(scratchpad compute_access/pz); its results were not opened and are not used.

## Data
- Lichess public puzzle database, the copy already cached in this session:
  /tmp/claude-0/s/444555599426/scratchpad/puzzledata/rg0.parquet (489,997 puzzles; columns FEN, Moves,
  Rating, RatingDeviation, Popularity, NbPlays, Themes; no PuzzleId / GameId column).
- Filter: RatingDeviation <= 100 (a settled rating), unique FEN.  Then 60,000 puzzles drawn uniformly at
  random, numpy seed 0.  Split by puzzle 60/20/20 = 36,000 train / 12,000 validation / 12,000 test, seed 0.
  (GameId is not in the file, so two puzzles from one game cannot be grouped; affects all readers equally.)
- Position: FEN after the first move in `Moves` (the position the solver faces).  Solution line = the
  remaining moves.

## Targets
(a) Puzzle rating: regression on the z-scored rating; metric Spearman on test.
(b) Ten themes: the ten most frequent themes (frequency among RD<=100 puzzles) after excluding tags that a
    simple rule gives from the position or that only encode length / phase / who played:
    excluded length tags: short, long, veryLong, oneMove; mate-length tags: mateIn1..mateIn5;
    excluded phase / material tags: opening, middlegame, endgame, rookEndgame, pawnEndgame, bishopEndgame,
    knightEndgame, queenEndgame, queenRookEndgame; excluded player metadata: master, masterVsMaster, superGM.
    KEPT (fixed): crushing, mate, advantage, fork, kingsideAttack, sacrifice, advancedPawn, defensiveMove,
    pin, discoveredAttack.
    Known weaknesses of this list, accepted now: crushing / mate / advantage are (nearly) one three-way
    partition by engine evaluation; "mate" contains the mateIn1 puzzles (about 44% of mates), which a
    one-ply rule finds.  They are kept because the rule "not computable by a simple rule from the position
    alone" keeps them.
    Metric: ROC AUC per theme on test, macro-averaged over the ten.

## Feature families
H (hidden, Maia-1900 only, no outputs): policy-head hidden vector a (post-ReLU, 64x64 = 4096; the "last
  hidden layer" of the repository's code), the tower's final block output per square (4096), the three
  mean-pooled tower taps of blocks 1, 3, 5 exposed by the loader (192), and the value head's hidden layer
  (post-ReLU dense1, 128).  8512 numbers.
N (everything non-hidden, together):
  - for each of Maia-1100, Maia-1500, Maia-1900: policy logits on the 1858 moves with illegal moves set to
    -30; softmax probabilities over legal moves (1858); sorted top-10 probabilities; entropy; max logit;
    WDL logits (3), WDL probabilities (3), W-L;  probability mass by from-square (64) and by to-square (64);
    descriptors of the net's top move (capture, check, promotion, moved piece type, captured piece type);
  - shared: legal-move mask (1858), number of legal moves, cross-net KLs, top-1 agreement, probability each
    net gives to the others' top move;
  - board: the non-redundant content of the lc0 input planes (12 piece planes x 64, mover-relative;
    castling rights; side to move; half-move clock; en-passant file), plus material counts and simple rule
    statistics of the position (in check, number of legal captures, number of checking moves).
  PRIMARY N EXCLUDES statistics of the solution line.  Reason: the solution line is produced by the same
  engine analysis that defines the puzzle and its themes; for a fresh position (the setting the proposed
  bridge would be used in) it is not available.  It is therefore treated as not available at test time.
N+ (secondary, reported, not the bar): N plus solution-line statistics: length; for the first three solver
  moves: capture, check, promotion, moved piece type, captured piece type; number of captures and checks
  in the line; last move is mate; and, per Maia net, probability / rank of the first solution move and
  whether the net's top move is the solution.
Also reported: board alone (the board block above); outputs alone (the three nets' output blocks and the
  shared block, without the board block and without top-move descriptors that need the board); untrained
  (the same 8512 hidden numbers from a Maia-1900 architecture with re-initialised weights, torch seed 0).

## Readers (all fitted on train; every choice below made on validation; test used once for scoring)
All inputs standardised with train mean / sd.
- linear: one linear map to 11 outputs (squared error for z-scored rating, logistic loss for each theme),
  L-BFGS, L2 penalty in {1, 1e-1, 1e-2, 1e-3} (x sum of squared weights, loss averaged over puzzles),
  100 iterations each, warm-started from strong to weak; penalty chosen per target on validation.
- MLP: two hidden layers, ReLU, dropout, 11 outputs, same losses averaged over outputs, AdamW, one-cycle
  schedule (max lr 1e-3), batch 256, 10 epochs.  Configurations: (width 512, dropout 0.2, weight decay
  1e-2) and (width 1024, dropout 0.5, weight decay 5e-2).  Configuration and epoch chosen per target on
  validation.  Same grid for every family (so N's MLP has the capacity of H's, and more parameters because
  its input is wider).
- trees (N and N+ only): scikit-learn HistGradientBoosting (lightgbm / xgboost are not installed), one model
  per target, learning rate 0.1, up to 300 trees, 31 leaves, max_features 0.5, on the compact part of N
  (everything except the three 1858-wide logit vectors, the three 1858-wide probability vectors and the
  legal mask); number of trees chosen per target on validation.
- Family score: for each target, the reader (linear / MLP config+epoch / trees) with the best validation
  metric is that family's reader for that target; its test metric is the family's score.
  H chooses among linear and MLP; N among linear, MLP and trees.  N thus gets at least H's tuning.

## The bar (fixed)
Let dR = Spearman_test(H) - Spearman_test(N) on rating, and dA = macro-average over the ten themes of
AUC_test(H) - AUC_test(N), family scores as defined above.  Paired bootstrap over the 12,000 test puzzles
(2,000 resamples, seed 0; the same resample for both families and all targets), percentile 95% intervals.
PASS iff dR >= 0.05 AND dA >= 0.05 (5 AUC points) AND both 95% intervals exclude zero (lower end > 0).
Anything else is a FAIL.  Both numbers and intervals are reported whatever happens.
H - N+ is reported the same way as secondary information and does not decide the gate.

## Not part of the gate / conditional
- A strong Leela net (T60 384x30) is cached locally.  It is added (outputs to N, hidden as a second H) only
  if a timing test shows all 60,000 positions can be run in <= 10 minutes on 2 threads; otherwise not run.
- No convolutional reader trained from scratch on the board is included (the specification asks for linear,
  MLP and trees).  If the gate passes, that control is still owed before a PASS is read as "information".
- Limits: 2 CPU threads, <= 6 GB memory, about 60 minutes compute.  If the time budget forces a reduction,
  the reduction is applied to the "also reported" readers first (board / outputs / untrained / N+), never
  to H or N, and is stated in the report.

## Addendum 1 (2026-12-25, written while features were being extracted, before any reader was fitted)
Implementation details fixed now, applied to every family alike:
- After standardising, inputs are clipped to +-10 train standard deviations (rare binary / near-zero
  probability columns otherwise reach 30+ sd); columns constant on train are set to 0.
- Linear reader: L-BFGS history 10, strong-Wolfe line search, theme biases initialised at the base-rate logit.
- MLP loss is the mean over the 11 outputs; torch seed 0; evaluated after every epoch.
- Trees: predictions kept at 25, 50, ..., 300 trees; the number is chosen among those on validation.
- Measured: Maia legal-move logits lie in about [-2, 18], so the registered fill of -30 for illegal moves
  is below every legal logit.

## Addendum 2 (2026-12-25 03:31 UTC, before any reader was fitted on the 60,000 puzzles)
- A code smoke test was run on a separate 2,000-puzzle draw kept in the scratchpad (not under this folder);
  the analysis script was exercised there only with predictions row-shuffled against the labels (chance
  level by construction), so no real reader score has been seen.
- Timing from that test: the trees cost roughly 1 to 1.5 minutes per target on the full data.  Under the
  registered reduction rule (secondary readers first) trees are fitted for N only; N+ gets linear and MLP,
  and trees only if time remains.  H and N are run exactly as registered.
- T60 timing test: see logs/t60_timing.log once run; decision rule unchanged.

## Addendum 3 (2026-12-25 03:38 UTC; H's readers still being fitted, no score computed or seen)
Measured cost of H's readers (about 7 minutes: linear 4 penalties ~170 s, MLP-512 ~70 s, MLP-1024 ~170 s)
puts the full plan at about 65 minutes, over budget.  Reduction, applied by the registered rule to the
"also reported" families only (outputs alone, untrained, N+): linear penalties {1e-1, 1e-2} only and the
MLP (512, 0.2, 1e-2) configuration only (env GATE_REDUCED=1).  Board alone keeps the full grid (it is
cheap).  H and N keep the full registered grid, and N keeps its trees.  Consequence: H - N+ compares a
fully tuned H with a less tuned N+, i.e. it is biased in H's favour; it remains secondary.
