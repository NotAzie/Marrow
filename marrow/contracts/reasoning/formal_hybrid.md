# reasoning/formal_hybrid.py

**Purpose:** Implement Allen's 13-relation Interval Algebra + 2D spatial consistency (`TemporalSpatialReasoner`), defeasible deontic/legal normative reasoning (`DeonticLegalReasoner`), and pure-stdlib linear system solving + Shannon-EIG discriminating experiment design (`MathematicalScientificReasoner`).

**Signature:**
- `TemporalSpatialReasoner()`
- `DeonticLegalReasoner()` (including `evaluate` and `arbitrate_moral_dilemma` with `utilitarian` / `rawls_maximin` / `nash_welfare` fairness modes)
- `MathematicalScientificReasoner()` (including `solve_linear_system`, `design_experiment`, and `discover_empirical_law`)

**Inputs:** Temporal interval constraints, 2D qualitative spatial relations, defeasible normative rules (`obligatory`/`permitted`/`forbidden`), linear systems `(A, b)`, and competing hypothesis likelihoods.

**Outputs:** Path-consistent interval tables, spatial cycle diagnostics, norm-resolved action permissions, exact linear solutions, and EIG-ranked scientific experiments.

**Failure modes:** Invalid modalities, singular matrices, or malformed dimensions raise `ValueError` or return `"singular"`/`consistent: False`.

**Invariant:** Pure Python stdlib, exact Allen composition derived from first-principles endpoint inequalities, deterministic precedence (`priority` > `lex_specialis`).
