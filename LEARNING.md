# Minerva Learning Consolidation

## Purpose

This document consolidates practical lessons learned while building Minerva through engine core development, search quality improvements, NNUE integration, and end-to-end training pipeline work.

The goal is to preserve working patterns, capture mistakes worth avoiding, and provide a reusable reference for future engine iterations.

## 1. Foundation Lessons: Correctness Before Speed

### 1.1 Board Representation and Move Integrity

- Bitboards simplify large portions of move generation and attack calculations, but only when invariants are enforced rigorously.
- Make and undo logic determines long-term engine stability. Any omission in castling rights, en-passant handling, promotion restoration, or halfmove/fullmove counters causes silent search corruption.
- Zobrist hashing should be treated as a correctness feature first, optimization feature second.

Key takeaway:
A fast engine with occasional state corruption is weaker than a slower engine with stable state transitions.

### 1.2 FEN Round-Trip Testing Is Non-Negotiable

- Parsing and serializing FEN must round-trip exactly for broad position classes.
- Engine trust increases significantly when every transformed position can be recreated byte-accurately.

Key takeaway:
FEN round-trip tests expose many hidden board-state bugs before they reach search.

## 2. Search Lessons: Strength Comes from Layering

### 2.1 Move Ordering Dominates Practical Strength

Major gain came from move ordering stack quality:
- TT move first
- Good captures before quiets
- Killers and countermoves
- History ordering for quiets

Key takeaway:
Alpha-beta quality depends more on move ordering discipline than on adding isolated pruning ideas.

### 2.2 Heuristics Must Be Tuned as a System

- Null move pruning, LMR, aspiration windows, futility, and SEE pruning interact.
- Over-aggressive settings can look good in NPS while reducing tactical reliability.
- Conservative defaults with incremental tuning are safer than large one-shot changes.

Key takeaway:
Search heuristics should be evolved in coordinated passes, not independently.

### 2.3 Quiescence Quality Is Essential

- Stand-pat logic, SEE filters, and in-check handling affect tactical floor strength.
- Poor qsearch behavior can erase benefits from deeper principal search.

Key takeaway:
Quiescence is not a small appendix to search; it is a major strength determinant.

## 3. Evaluation Lessons: Explainability Accelerates Progress

### 3.1 Classical Breakdown Still Matters in an NNUE Era

- Componentized evaluation breakdown (material, PST, pawn structure, mobility, king safety, bishop pair, rook files, outposts) enabled fast diagnosis.
- Tooling such as explain output is critical for understanding non-obvious shifts in position scoring.

Key takeaway:
Explainable evaluation surfaces reduce debugging time and increase confidence during integration.

### 3.2 Clear Integration Boundaries Prevent Rewrites

- Using a structured EvalBreakdown and keeping total as a stable scalar interface made NNUE integration safer.
- Existing search code remained stable because evaluation contract stayed stable.

Key takeaway:
Stable interfaces reduce integration risk when replacing major subsystems.

## 4. NNUE Integration Lessons

### 4.1 File Format Contracts Must Be Explicit

Critical enforcement points:
- Magic
- Version
- Architecture hash
- Exact byte layout and array order

Key takeaway:
Weight loading should fail loudly on any mismatch. Silent acceptance creates impossible debugging sessions.

### 4.2 Architecture Hashing Prevents Expensive Mistakes

- FNV-1a hash over architecture constants (input size, layer sizes, shifts, scale) prevents stale or incompatible weights from being loaded.

Key takeaway:
Schema/version safety checks are worth implementing early, not after the first corrupted run.

### 4.3 Perspective Handling Is a Common Failure Point

- Model output perspective and engine output perspective must be reconciled consistently.
- Verification must compare in one fixed perspective (for example, White perspective) before computing error budgets.

Key takeaway:
Many apparent quantization bugs are actually perspective-convention bugs.

## 5. Data Pipeline Lessons (Phase 6a/6b)

### 5.1 Data Volume and Filter Selection Control Model Ceiling

- Very strict Elo filtering can collapse dataset size and damage training effectiveness.
- Dataset quality must balance player strength, sample count, and practical throughput.

Key takeaway:
A slightly noisier but much larger dataset often outperforms a tiny high-purity dataset.

### 5.2 One Sample per Game Is Often Too Conservative

- One position per game reduces correlation but can underutilize large PGN corpora.
- Controlled multi-sampling per game improves sample volume while retaining diversity.

Key takeaway:
Correlation reduction should be tuned, not maximized blindly.

### 5.3 Binary Dataset Formats Need Header Integrity

- Fixed magic/version/count headers plus strict patching on completion (including interrupted runs) prevent invalid downstream processing.

Key takeaway:
Data formats should be resumable and self-validating by design.

### 5.4 Feature Precomputation Keeps Training Efficient

- Converting FEN records to fixed-width HalfKP records before training avoids repeated CPU-heavy feature extraction.
- Memory-mapped loading enables large datasets without high RAM pressure.

Key takeaway:
Precompute once, train many times.

## 6. Training Loop Lessons (Phase 6c)

### 6.1 Architecture Parity with C++ Is Mandatory

- Layer dimensions, feature indexing, activation behavior, and output scaling must mirror engine-side assumptions.
- Small mismatches become major inference divergence after quantization.

Key takeaway:
Training code is part of engine correctness, not a separate experiment.

### 6.2 Target Design Matters

- Blended WDL target from engine score and game result can stabilize supervision compared with raw centipawn regression alone.

Key takeaway:
Target shaping often improves robustness more than optimizer tinkering.

### 6.3 Operational Stability Features Are Essential

- Gradient clipping, scheduled LR decay, periodic checkpoints, and early stopping reduce wasted long runs.

Key takeaway:
Long training runs need operational safeguards as much as mathematical design.

## 7. Quantization and Export Lessons (Phase 6d)

### 7.1 Shape and Layout Errors Are the Primary Risk

- Layer order and matrix orientation differences between frameworks and C++ inference code are frequent failure sources.
- Explicit shape assertions plus expected output file size checks catch these early.

Key takeaway:
Quantization code should validate both numerics and binary layout.

### 7.2 Error Budgets Need Automated Verification

- Compare C++ integer inference against float model across a curated position set.
- Track max, mean, and high-percentile errors with strict pass/fail threshold.

Key takeaway:
Quantization is complete only when verified end-to-end, not when a file is written.

## 8. Iterative Bootstrap Lessons (Phase 6e)

### 8.1 Self-Play Generation Needs Reproducible Wrappers

- Scripted cutechess invocations with round IDs, logging, and configurable depth/games improve repeatability.

Key takeaway:
Reproducibility must be built into the command surface, not reconstructed from terminal history.

### 8.2 Rescoring Pipeline Must Match Core Dataset Schema

- Self-play rescoring output should be schema-compatible with primary extraction output so downstream feature tooling remains unchanged.

Key takeaway:
Schema continuity across data sources reduces code duplication and integration bugs.

## 9. Debugging and Validation Lessons

### 9.1 High-Value Checks to Keep

- Perft regression positions
- Eval explain snapshots
- NNUE load contract checks
- Binary file size and shape assertions
- Dataset validator (distribution, duplicates, count integrity)

Key takeaway:
A small set of targeted validators can prevent most expensive regressions.

### 9.2 Duplicate Records Are Not Binary Good/Bad

- Some duplicate FEN presence is expected in large corpora.
- Duplicate rates should be monitored as a metric, not treated as immediate failure unless thresholds are exceeded.

Key takeaway:
Data diagnostics need thresholds and context, not absolute zero targets.

## 10. Performance and Reliability Lessons

### 10.1 Reliability First, Then Optimization

- Correct scalar NNUE path before incremental updates and SIMD acceleration.
- Deterministic behavior and test confidence should precede micro-optimizations.

Key takeaway:
Optimization without reliable baseline behavior increases total development time.

### 10.2 Benchmarking Needs Fixed References

- NPS alone is insufficient.
- Track depth, node counts, position suites, and consistency across revisions.

Key takeaway:
Useful performance measurement combines speed and search behavior consistency.

## 11. Process and Engineering Lessons

### 11.1 Phase Splitting Improves Delivery

- Breaking large milestones into narrower sub-phases (6a to 6e) made progress measurable and reduced context-switching cost.

Key takeaway:
Small, verified milestones are superior to large, monolithic deliverables.

### 11.2 Tooling and Scripts Are First-Class Assets

- launch scripts, pipeline wrappers, validators, and explain tools significantly reduced manual error and repeated setup effort.

Key takeaway:
Automation quality directly impacts model and engine quality.

### 11.3 Long-Running Jobs Need Operational Discipline

- Background process management, clear logs, and restart-safe outputs are required for multi-hour data and training jobs.

Key takeaway:
Operational hygiene is part of machine learning engineering, not peripheral work.

## 12. Recommended Working Standards Going Forward

1. Preserve strict contracts between Python training stack and C++ inference stack.
2. Keep architecture constants centralized and hash-protected.
3. Validate every major artifact with an explicit checker before downstream use.
4. Prefer schema-compatible data outputs across all pipelines.
5. Record run metadata (dataset filter settings, sampling rate, checkpoint origin) for each training round.
6. Treat reproducibility as a deliverable.

## 13. Open Risks to Watch

- Dataset-size shortfall due to over-filtering.
- Quantization clipping spikes if weight scales drift.
- Perspective mismatches between Python and C++ outputs.
- Performance regressions from search tuning without paired tactical validation.
- Bootstrap overfitting if self-play data dominates without balance controls.

## 14. Summary

The strongest overall lesson is that chess-engine strength growth depends on disciplined system design, not isolated improvements. Correctness infrastructure, consistent contracts, reproducible pipelines, and targeted validation created the foundation that allowed search and NNUE quality to scale safely.
