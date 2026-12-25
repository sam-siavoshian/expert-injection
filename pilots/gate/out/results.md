# Gate results

train/validation/test = 36000/12000/12000 puzzles

| family | reader | rating Spearman (test) | theme macro-AUC (test) |
|---|---|---|---|
| H | linear | 0.4830 | 0.8326 |
| H | mlp | 0.5205 | 0.8423 |
| H | best | 0.5205 | 0.8422 |
| N | linear | 0.4924 | 0.8156 |
| N | mlp | 0.5051 | 0.8177 |
| N | trees | 0.5464 | 0.8471 |
| N | best | 0.5464 | 0.8471 |
| Nplus | linear | 0.7798 | 0.9012 |
| Nplus | mlp | 0.7624 | 0.8984 |
| Nplus | trees | 0.8204 | 0.9426 |
| Nplus | best | 0.8204 | 0.9426 |
| board | linear | 0.3230 | 0.7785 |
| board | mlp | 0.4072 | 0.7994 |
| board | best | 0.4072 | 0.7994 |
| outputs | linear | 0.4273 | 0.7885 |
| outputs | mlp | 0.4454 | 0.7917 |
| outputs | best | 0.4454 | 0.7938 |
| U | linear | 0.2700 | 0.7449 |
| U | mlp | 0.3172 | 0.7616 |
| U | best | 0.3172 | 0.7616 |

Family score = 'best' row (reader chosen per target on validation). 95% bootstrap intervals of family scores:

- H: rating 0.5059..0.5354; themes 0.8379..0.8466
- N: rating 0.5321..0.5596; themes 0.8428..0.8511
- Nplus: rating 0.8134..0.8268; themes 0.9404..0.9449
- board: rating 0.3912..0.4224; themes 0.7946..0.8041
- outputs: rating 0.4297..0.4608; themes 0.7888..0.7988
- U: rating 0.3012..0.3336; themes 0.7568..0.7667

| difference | rating Spearman [95% CI] | theme macro-AUC [95% CI] |
|---|---|---|
| H-N | -0.0259 [-0.0381, -0.0133] | -0.0049 [-0.0084, -0.0012] |
| H-Nplus | -0.2999 [-0.3137, -0.2858] | -0.1005 [-0.1044, -0.0964] |
| H-board | +0.1133 [+0.0994, +0.1273] | +0.0428 [+0.0386, +0.0468] |
| H-outputs | +0.0751 [+0.0621, +0.0883] | +0.0483 [+0.0444, +0.0527] |
| H-U | +0.2033 [+0.1867, +0.2194] | +0.0805 [+0.0761, +0.0853] |

Per-theme test AUC of each family's chosen reader:

| target | H | N | Nplus | board | outputs | U |
|---|---|---|---|---|---|---|
| rating | 0.5205 | 0.5464 | 0.8204 | 0.4072 | 0.4454 | 0.3172 |
| crushing | 0.7916 | 0.7892 | 0.8865 | 0.7630 | 0.7451 | 0.7295 |
| mate | 0.9172 | 0.9223 | 0.9990 | 0.8667 | 0.8524 | 0.7989 |
| advantage | 0.8033 | 0.8082 | 0.8770 | 0.7657 | 0.7608 | 0.7354 |
| fork | 0.7936 | 0.7908 | 0.9336 | 0.7430 | 0.7304 | 0.6908 |
| kingsideAttack | 0.9514 | 0.9641 | 0.9889 | 0.9437 | 0.8869 | 0.9309 |
| sacrifice | 0.8101 | 0.8169 | 0.9904 | 0.7400 | 0.7732 | 0.7014 |
| advancedPawn | 0.9471 | 0.9479 | 0.9959 | 0.9275 | 0.9100 | 0.9011 |
| defensiveMove | 0.8124 | 0.8304 | 0.9691 | 0.8007 | 0.7906 | 0.7358 |
| pin | 0.7954 | 0.7875 | 0.8515 | 0.7324 | 0.7354 | 0.7157 |
| discoveredAttack | 0.7994 | 0.8135 | 0.9343 | 0.7110 | 0.7535 | 0.6768 |

**Gate: FAIL** (dR >= 0.05 and dA >= 0.05 and both 95% intervals exclude zero)
