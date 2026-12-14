# Failure Ledger 000 — Constitution Bootstrap

- **Label:** `observation` + `verified knowledge`
- **What was wrong:** Prior capability scorecards (`marrow/self/capabilities.py`) promoted capabilities like `Persistent memory` to `Robust` without requiring (a) `20/20` blind randomized runs with full state reset between runs, (b) unprompted context-triggered recall across `5,000` intermediate ticks (`sqlite_store.py` capped FTS queries to the first 12 raw tokens and had no unprompted `RuntimeKernel.perceive` trigger), (c) ablation testing proving removal regresses the behavior, or (d) adversarial Breaker sign-off.
- **Rule changed:** Reset Constitution `scorecard.md` to `ABSENT` (`UNKNOWN` for Tier 5) across all 42 capabilities. No status may advance until `20/20` blind reset runs pass, component ablation regresses cleanly, and Breaker objections are resolved in `evidence/<id>.md`.
