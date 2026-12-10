# Minerva Learning Consolidation

## Purpose

This document consolidates practical lessons learned while building Minerva through engine core development, search quality improvements, NNUE integration, and end-to-end training pipeline work.

The goal is to preserve working patterns, capture mistakes worth avoiding, and provide a reusable reference for future engine iterations.

## 1. Foundation Lessons: Correctness Before Speed

### 1.1 Board Representation and Move Integrity

- Bitboards simplify large portions of move generation and attack calculations, but only when invariants are enforced rigorously.
- Make and undo logic determines long-term engine stability. Any omission in castling rights, en-passant handling, promotion restoration, or halfmove/fullmove counters causes silent search corruption.
- Zobrist hashing should be treated as a correctness feature first, optimization feature second.
- Playing every pseudo-legal move to test legality is a good first version and an expensive one to keep. Computing checkers and pins once per position made move generation 2.7 times faster; only en passant is still tested by playing it.
- Move strings need their own tests. A queen promotion printed a NUL byte instead of `q`, which showed up as illegal moves in 46 of 100 match games rather than as a test failure.

Key takeaway:
A fast engine with occasional state corruption is weaker than a slower engine with stable state transitions.

### 1.2 FEN Round-Trip Testing Is Non-Negotiable

- Parsing and serializing FEN must round-trip exactly for broad position classes.
- Engine trust increases significantly when every transformed position can be recreated byte-accurately.
- Hand-written test positions can be illegal (no king, or the side not to move in check). Check them with a reference library before treating a surprising answer as an engine bug.

Key takeaway:
FEN round-trip tests expose many hidden board-state bugs before they reach search.

## 2. Search Lessons: Strength Comes from Layering

### 2.1 Move Ordering Dominates Practical Strength

Major gain came from move ordering stack quality:
- TT move first
- Good captures before quiets
- Killers and countermoves
- History ordering for quiets

Picking the next best move only when it is needed avoids sorting moves that a cutoff means are never searched, without changing the order.

Key takeaway:
Alpha-beta quality depends more on move ordering discipline than on adding isolated pruning ideas.

### 2.2 Heuristics Must Be Tuned as a System

- Null move pruning, LMR, aspiration windows, futility, and SEE pruning interact.
- Over-aggressive settings can look good in NPS while reducing tactical reliability.
- Conservative defaults with incremental tuning are safer than large one-shot changes.
- Give every technique an on/off switch and every constant a UCI option. Both are cheap, and without them nothing can be measured or tuned.
- Switching techniques off one at a time (600 games each) showed where the strength is: late move reductions about 120 Elo, reverse futility 90, late move pruning 60. Null move managed only 20, and the other five were within the ±20 margin, which means unproven either way at this sample size and time control.
- Small details matter: a repetition check that looks at the wrong plies, or an excluded move that leaks into child nodes, weakens play without crashing.

- Tuning ten constants together by self-play (SPSA, 1,500 rounds of 12 games) gained about 21 ± 9 Elo, confirmed in a separate 2,760-game match at a longer time control. Late move pruning ended at its lower limit, so that range was too narrow.

Key takeaway:
Search heuristics should be evolved in coordinated passes, not independently.

### 2.3 Quiescence Quality Is Essential

- Stand-pat logic, SEE filters, and in-check handling affect tactical floor strength.
- Poor qsearch behavior can erase benefits from deeper principal search.
- A comment is not behaviour: the capture generator was documented as including promotions but skipped quiet ones.

Key takeaway:
Quiescence is not a small appendix to search; it is a major strength determinant.

## 3. Evaluation Lessons: Explainability Accelerates Progress

### 3.1 Named Terms Still Matter in an NNUE Era

- Componentized evaluation breakdown (material, PST, pawn structure, mobility, king safety, bishop pair, rook files, outposts) enabled fast diagnosis.
- Tooling such as explain output is critical for understanding non-obvious shifts in position scoring.
- A few probe positions with known answers (queen missing, bare rook, bare pawn) showed in seconds that the network valued a queen at about a third of its worth. Training loss had not hinted at it, and the cause turned out to be a capped output (6.3).
- Adding material back on top of the network (`NNUEMaterial`) narrowed the gap to the classical eval from about 320 to about 170 Elo, which confirmed that material was the weak point but did not fix it.
- Changing evaluation weights does not guarantee a different playing style. The personalities differed little in captures, checks and sacrifices, and one was about 84 Elo weaker than the default.
- Testing that personality one change at a time found the cause: deeper null-move pruning alone cost 51 Elo and changed nothing about style, while a 10% material discount (-23) and draw-friendly contempt (-21) cost more than they were worth at full strength. Halving the last two and dropping the first brought it to -35 ± 21. Measure every component of a personality separately; the sum hides which one is a pure loss.
- Rated against Stockfish's limited-strength levels, the engine came out at about 2500 (2400-2500 before the retrained network). The levels do not scale evenly at fast time controls: Minerva scored 22% against the 2800 setting and 5% against 3190, which a straight Elo scale would not predict. Anchor on the level where the score is near 50% and use enough games there.

Key takeaway:
Explainable evaluation surfaces reduce debugging time and increase confidence during integration.

### 3.2 Clear Integration Boundaries Prevent Rewrites

- Using a structured EvalBreakdown and keeping total as a stable scalar interface made NNUE integration safer.
- Existing search code remained stable because evaluation contract stayed stable.

Key takeaway:
Stable interfaces reduce integration risk when replacing major subsystems.

## 4. NNUE Integration Lessons

### 4.1 Know Exactly What the Network Computes

```
inputs     40,960 HalfKP features per perspective
           index = king_sq * 640 + (piece_type * 2 + is_opponent) * 64 + piece_sq
           kings are not features; at most 30 are active
           Black's perspective sees the board mirrored (sq ^ 56)
transform  shared 40,960 -> 512, one accumulator per perspective, clipped to [0, 1]
layer 2    [side to move | other] 1,024 -> 32, clipped to [0, 1]
output     32 -> 1, times 400: centipawns for the side to move
size       21,005,377 parameters; the quantized file is about 40 MB
```

Writing this out exposed two design gaps in the first full network that the tests had not caught. Both are fixed in the layout above.

- **Black's perspective was not mirrored.** The shared transformer used raw squares, so "my pawn one step from promotion" was a different weight for each colour, and the two collided when kings crossed the board. A position and its colour-swapped twin differed by 64 cp on average over 93 positions (median 40, worst 371). A unit test now requires them to be identical.
- **There was no side-to-move input.** Inputs were always [white | black] with the sign flipped for Black, so the start position read +30 with White to move and -30 with Black to move. The network could not know who had the tempo.

Key takeaway:
Test the properties a correct evaluator must have (colour symmetry, a sensible tempo effect), not only that two implementations agree.

### 4.2 File Format Contracts Must Be Explicit

Critical enforcement points:
- Magic
- Architecture hash
- Exact byte layout and array order

Before the first release, version numbers and backward-compatibility paths add code without protecting anyone; the architecture hash already rejects stale files.

Key takeaway:
Weight loading should fail loudly on any mismatch. Silent acceptance creates impossible debugging sessions.

### 4.3 Architecture Hashing Prevents Expensive Mistakes

- FNV-1a hash over architecture constants (input size, layer sizes, shifts, scale) prevents stale or incompatible weights from being loaded.
- The hash is order-sensitive and lives in two languages. When a constant was added in a different position on each side, the engine refused the file, which is the failure you want.
- The hash covers sizes and scales, not meaning. A change to feature indexing or input order keeps the same hash, so add it to the mixed constants when it changes.

Key takeaway:
Schema safety checks are worth implementing early, not after the first corrupted run.

### 4.4 Perspective Handling Is a Common Failure Point

- Model output perspective and engine output perspective must be reconciled consistently.
- Verification must compare in one fixed perspective (for example, White perspective) before computing error budgets.

Key takeaway:
Many apparent quantization bugs are actually perspective-convention bugs.

### 4.5 Incremental Updates Need an Equivalence Test

- A move changes only a few features, so the accumulator is updated by adding and subtracting 512-wide columns instead of summing about 30 of them again.
- Here updates are lazy: `make_move` records the changed pieces, and evaluation replays them from the nearest computed ancestor (at most 8 plies back).
- A king move changes every feature of that side, so that perspective is rebuilt.
- This is easy to get subtly wrong on castling, promotion and en passant. Test that the incremental result equals a from-scratch evaluation across many games.
- Cached values belong to one network: loading another must invalidate them.
- The first dense layer uses ARM `sdot` and skips groups of four zero activations.

Key takeaway:
Every cache needs a test against the slow path and a clear moment when it is thrown away.

## 5. Data Pipeline Lessons

### 5.1 What the Data Actually Contained

Self-play at 5,000 nodes per move with the classical eval, 7 processes on an M1:

| Item | Value |
|---|---|
| Positions / games | 30,100,159 / 315,520 (about 95 per game) |
| Time | 9.7 hours, about 123 positions per second per process (a later 30M run took 7.1 hours) |
| Opening | 8-9 random plies, rejected beyond ±80 cp (about 40% rejected) |
| Skipped | in check, best move a capture or promotion, mate scores, beyond ±2000 cp, repeats |
| Game endings | 68% adjudicated wins (±2500 for 4 plies), 8% mates, 24% draws |
| Labels, from a 3-million sample | 49% beyond ±200 cp, 29% beyond ±400, 9% beyond ±900 |
| Material, same sample | 34% differ by 3+ points, 5% by 9+, queen counts differ in 9% |
| Results (White win / draw / loss) | 36.6 / 26.7 / 36.7% |

- The first network (0.7M positions from human games) lost 143 of 144 games to the classical eval. The 30M self-play network was far better and still lost.
- Our first explanation for the second failure was that the filters had removed lopsided positions. Counting them showed that was wrong: there are plenty. The cause was in the output layer (6.3).
- Feature coverage is uneven: half of all activations fall on 8 king squares, and about a quarter of the possible features appeared fewer than 100 times in the sample.
- A network taught by an evaluation at a shallow node budget is mostly learning to imitate that evaluation, while searching more slowly.

Key takeaway:
Measure the dataset before blaming it.

### 5.2 Generate Data with the Engine Itself

- Writing feature records straight from self-play removes the PGN parsing, rescoring and conversion steps, and the bugs between them.
- Several processes with different seeds scale well. Duplicates are removed only within one process.
- Store everything a later design might need. The first record kept neither the side to move nor enough to recover it, so fixing 4.1 meant generating all the data again.

Key takeaway:
The shortest pipeline from position to training record is the easiest to trust, and a compact record is only as good as what it keeps.

### 5.3 Binary Dataset Formats Need Header Integrity

```
header  16 bytes   "MFTS", uint32 format, uint64 record count
record 136 bytes   uint16 us[32], uint16 them[32] (0xFFFF = empty),
                   float32 score (cp), float32 result (1 / 0.5 / 0),
                   both from the side to move's point of view
```

- The record count is written when a shard closes, so an unfinished shard reads as empty instead of as garbage.

Key takeaway:
Data formats should be resumable and self-validating by design.

### 5.4 Feature Precomputation Keeps Training Efficient

- Fixed-width records avoid repeated CPU-heavy feature extraction.
- Memory-mapped loading handles the 4.09 GB file on an 8 GB machine.
- One tensor per sample in Python was far too slow. Reading a whole batch with one sorted index read, on a background thread, fixed it.

Key takeaway:
Precompute once, train many times.

## 6. Training Loop Lessons

### 6.1 The Recipe Used

| Setting | Value |
|---|---|
| Target | `0.75 * sigmoid(score / 400) + 0.25 * result` |
| Loss | mean squared error against `sigmoid(output / 400)` |
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-4, gradient norm clipped to 1.0 |
| Schedule | cosine decay to 1e-5, stepped per batch |
| Batches | 16,384 positions, 1,818 per epoch, 36,360 steps in total |
| Split | 99% training, 1% validation (random by position in that run) |
| Stopping | patience 3 (never triggered) |
| Run | 20 epochs, 28.2 hours on Apple MPS, about 6,300 positions per second |

| Epoch | 1 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| Validation loss | 0.0548 | 0.0356 | 0.0234 | 0.0190 | 0.0183 |

Key takeaway:
Write the recipe down with the result, or the next run cannot be compared with this one.

### 6.2 Target Design Matters

- Training in win-probability space keeps huge scores from dominating the loss: 100 cp matters near equality and hardly at all at +900.
- Weight the blend by how trustworthy each part is: search scores 75%, self-play results 25%.
- The scale (400) is used by both the loss and the integer export, so changing it touches both.

Key takeaway:
Target shaping often improves robustness more than optimizer tinkering.

### 6.3 Output Units Must Match the Optimizer's Step Size

This was the main fault of the first full network. The figures here and in 6.1 are from that run.

- The last layer produced centipawns directly: `output = l3(hidden)`, with `hidden` in [0, 1]. To say +900, its 32 weights and bias must add up to 900.
- Adam moves each parameter by roughly the learning rate per step, whatever the size of the gradient. Summed over this schedule that is about 18.
- The trained output weights have a mean absolute value of 17.98, with a largest of 18.33. They travelled at full speed for the whole run and ran out of schedule.
- So the network can only produce **-308 to +268 cp**, while 29% of its labels are beyond ±400. A missing queen read as -307, which is the floor.
- The fix keeps the layer's weights near 1 and applies the scale outside it (`output = l3(hidden) * 400`). The output weights are now int16, since int8 would still have capped the score near ±1,300 cp. Training logs the reachable output range after every epoch.
- Loss fell smoothly for 20 epochs and training and validation loss stayed close. Nothing in the curves said the output was capped.

Key takeaway:
After a short pilot, check that the network can actually produce the largest value you need. One line (`min` and `max` of its output) would have saved a 28-hour run.

The retrain with the fixes could say -1592 to +1379 cp after one epoch. It scores a missing queen near -1060, a rook -620, a knight -435 and a pawn -107.

It also showed a new problem. Validation loss was best after the first epoch:

| Epoch | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Training loss | 0.0084 | 0.0057 | 0.0049 | 0.0044 |
| Validation loss | 0.0083 | 0.0084 | 0.0085 | 0.0086 |

Early stopping ended the run after epoch 4 and the epoch 1 weights were exported. The widening gap is overfitting.

Two things were wrong. The cosine schedule was sized for 20 epochs, so the learning rate was still near 1e-3 when validation was best and never settled. And 30M positions is little for 21M parameters, so later epochs memorised. Screening on the first 8M positions (3 epochs, validation loss at the end; about 5 minutes per epoch because the subset stays in memory):

| Setting | Validation loss |
|---|---|
| Schedule sized to the run | 0.00872 |
| plus flipping half of each batch left to right | 0.00817 |
| plus weight decay 0.05 (was 1e-4) | 0.00812 |

All three beat the original full-data best (0.00829) while using a quarter of the data. The flip is exact: a mirrored board has the same evaluation, and the feature index can be flipped in place (checked against python-chess flipped boards). It only misstates castling rights, which the data does not record. Validation loss now falls to the end of the schedule instead of turning up.

### 6.4 Match the Integer Format During Training

- Layer dimensions, feature indexing, activations and output scale must mirror the engine.
- Layer 2 and output weights are clamped after every step to what their integer types can hold (±1.98 for int8 layer 2, about ±26 for int16 output), so export never clips them.
- The transformer is not clamped and did not need it: exported values span -466 to 340 of an int16.

Key takeaway:
Training code is part of engine correctness, not a separate experiment.

### 6.5 Operational Stability

- Checkpoints are written to a temporary file and renamed, so a kill cannot leave half a file.
- Time estimates from a short pilot were optimistic: 20 epochs took 28 hours, and one epoch took twice as long as the others.
- A random split by position puts neighbours from one game on both sides and flatters the validation loss. Validation now uses the last 1% of the file.
- Resuming has to restore more than the weights: the best loss so far, the early-stopping count and the shuffle order. The first version restored none of them correctly.

Key takeaway:
Long training runs need operational safeguards as much as mathematical design.

## 7. Quantization and Export Lessons

### 7.1 The Integer Scheme

| Array | Type | Scale applied to the float value |
|---|---|---|
| Transformer weights, biases | int16 | 508 (127 × 4) |
| Layer 2 weights | int8 | 64 |
| Layer 2 biases | int32 | 127 × 64 |
| Output weights | int16 | 400² / 127 |
| Output bias | int32 | 400² |

```
activation1 = clamp((accumulator + 2) >> 2, 0, 127)
activation2 = clamp((layer2_sum + 32) >> 6,  0, 127)
centipawns  = (output_bias + dot(activation2, output_weights)) / 400
```

- Round before shifting. Flooring layer 2 biased every neuron downwards, which matters once output weights are large.
- A parity error in centipawns grows with the output weights: a network that can say +900 amplifies layer 2 rounding that a capped one hid.
- PyTorch stores dense weights as [out, in]; the engine reads [in, out], so layer 2 is transposed on export.
- Shape assertions and an exact file-size check catch layout mistakes early.

Key takeaway:
Quantization code should validate both numerics and binary layout.

### 7.2 Error Budgets Need Automated Verification

- Compare C++ integer inference against the float model on a fixed position set, tracking max, mean and 95th percentile against a limit (5 cp).
- Test with trained weights. A throwaway network passed within about 1 cp; the real one was off by up to 22 cp.
- Quantize one stage at a time to find the source. The transformer caused nearly all of it, because up to 30 coarsely rounded weights add up in each neuron. Storing it 4 times finer cut the mean error from 4.9 to 1.8 cp and the worst to 9.1 cp, still above the limit on 8 of 93 positions.
- Fixing a real flaw is not the same as fixing the main problem: this explained very little of the strength gap.
- A parity check shows that two implementations agree. It passed while both were equally capped (6.3).

Key takeaway:
Quantization is complete only when verified end-to-end, not when a file is written.

## 8. Iterative Bootstrap Lessons

### 8.1 Long Runs Need Reproducible, Resumable Wrappers

- One script with a marker file per phase (generate, merge, train, export) lets an interrupted multi-day run continue.
- Keep run data and binaries outside the repository and outside temporary folders.

Key takeaway:
Reproducibility must be built into the command surface, not reconstructed from terminal history.

### 8.2 Promote a Network Only on Match Results

- A new network replaces the current evaluation only after it wins a match against it. Until then the classical eval stays the default and the network is opt-in.
- The capped network measured about -320 Elo against the classical eval, and about -170 with material added back.
- The fixed network won: +48 ± 23 Elo at 8+0.08 (756 games, SPRT [0, 10] passed), after only +12 ± 23 at 5+0.05 (600 games). A network searches fewer positions per second, so it can look weaker at very short time controls.
- The retrained network (mirror augmentation, weight decay 0.05, 4-epoch schedule) reached validation loss 0.007639 against 0.00829 and beat the first network by +80 ± 23 Elo at 8+0.08 (600 games, no forfeits). It is now the built-in network.
- It then replaced the classical eval completely and is built into the program. The positional terms survive only for explanations and personalities.
- A second round of self-play only makes sense from a teacher that is worth imitating.

Key takeaway:
The match decides, not the loss curve.

## 9. Debugging and Validation Lessons

### 9.1 High-Value Checks to Keep

- Perft regression positions
- A deterministic `bench` node count: a speed change must leave it identical
- Eval explain snapshots
- NNUE load contract checks and incremental-versus-scratch equality
- Binary file size and shape assertions
- ThreadSanitizer on a multi-threaded search that is interrupted by new commands
- A reference implementation for external formats (published Polyglot keys, `python-chess` for tablebases: 400 of 400 endgames agreed)

Key takeaway:
A small set of targeted validators can prevent most expensive regressions.

### 9.2 Distrust the Test Before the Result

- An early match was invalid because the old binary crashed when sent a `Hash` option.
- Time forfeits looked like a time-management bug. They came in groups the size of the match concurrency, with equal overruns on both sides: the Mac was going to sleep. Block sleep during matches and run on power.
- Verify downloads. One tablebase file arrived incomplete and the script still exited successfully.
- Small samples mislead; report the error margin and wait for the test to finish.

Key takeaway:
Look at how games ended, not only at the score.

### 9.3 Protocol Edges Hide Real Bugs

- A `stop` arriving just as a search started was overwritten, and the engine hung.
- Commands sent during a search changed data the search threads were reading.
- Fixed-size arrays for game history and search depth held until something unusual happened.

Key takeaway:
Send the engine hostile and badly timed input, not only well-behaved games.

## 10. Performance and Reliability Lessons

### 10.1 Reliability First, Then Optimization

- Correct scalar NNUE path before incremental updates and SIMD acceleration.
- Deterministic behavior and test confidence should precede micro-optimizations.
- Once correctness was pinned down, speed paid well: nearly doubling nodes per second, with a set of bug fixes, measured +114 ± 31 Elo.
- Threads can share a transposition table without locks if a torn entry can never match a key (store `key ^ data` beside `data`).

Key takeaway:
Optimization without reliable baseline behavior increases total development time.

### 10.2 Benchmarking Needs Fixed References

- NPS alone is insufficient.
- Track depth, node counts, position suites, and consistency across revisions.
- Very short timings are noise; one suggested a slowdown where a longer run showed a 2.7 times speed-up.

Key takeaway:
Useful performance measurement combines speed and search behavior consistency.

## 11. Process and Engineering Lessons

### 11.1 Small Verified Steps Improve Delivery

- Breaking large milestones into narrower pieces made progress measurable and reduced context-switching cost.

Key takeaway:
Small, verified milestones are superior to large, monolithic deliverables.

### 11.2 Tooling and Scripts Are First-Class Assets

- Data generation, match, ablation and tuning scripts and the explain tool significantly reduced manual error and repeated setup effort.
- Keep personal paths out of scripts so they work on another machine.

Key takeaway:
Automation quality directly impacts model and engine quality.

### 11.3 Long-Running Jobs Need Operational Discipline

- Background process management, clear logs, and restart-safe outputs are required for multi-hour data and training jobs.

Key takeaway:
Operational hygiene is part of machine learning engineering, not peripheral work.

### 11.4 A Stub Is Not a Feature

- The opening book read the right file format but looked positions up with the engine's own hash, so no real book could match. The tablebase module was empty. Both looked finished from the option list.
- Remove what does not work, or finish it and test it against something external.

Key takeaway:
Only list a capability once a test shows it doing its job.

## 12. Recommended Working Standards Going Forward

1. Preserve strict contracts between Python training stack and C++ inference stack.
2. Keep architecture constants centralized and hash-protected.
3. Validate every major artifact with an explicit checker before downstream use.
4. Accept a change to search or evaluation only after a match shows it helps.
5. Record run metadata (data filters, node budget, checkpoint origin) for each training round.
6. Treat reproducibility as a deliverable.
7. Before a long training run, train briefly and check the output range, colour symmetry and a few known positions.

## 13. Open Risks to Watch

- The network overfits after one epoch, so it is weaker than the design may allow.
- Training data that lacks whole classes of positions.
- Quantization clipping spikes if weight scales drift.
- Perspective mismatches between Python and C++ outputs.
- Performance regressions from search tuning without paired tactical validation.
- Bootstrap overfitting if self-play data dominates without balance controls.
- Strength measured only against itself: self-play gains can overstate gains against other engines.

## 14. Summary

The strongest overall lesson is that chess-engine strength growth depends on disciplined system design, not isolated improvements. Correctness infrastructure, consistent contracts, reproducible pipelines, and targeted validation created the foundation that allowed search and NNUE quality to scale safely.
