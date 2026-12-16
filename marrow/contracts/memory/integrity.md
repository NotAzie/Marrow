# memory/integrity.py

**Purpose:** Enforce epistemic integrity across memory: SHA-256 payload digests, false-memory and DRM associative lure screening, calibrated Beta-binomial confidence intervals with anti-collusion discounting, corruption repair, and identity commitment consistency.

**Signature:**
- `payload_digest(record)`
- `FalseMemoryDetector(lure_threshold=0.72, low_source_threshold=0.35)`
- `MemoryConfidenceModel(prior_alpha=1.5, prior_beta=1.5)`
- `MemoryRepairEngine()`
- `IdentityConsistencyEngine()`

**Inputs:** Candidate or persisted memory records, source trust histories, associative similarity vs. literal overlap metrics, backup dictionaries, optional `CognitiveStore` handles, and identity trait commitments.

**Outputs:** Screening verdicts (`verified`/`suspect`/`false_memory`), calibrated mean + 95% credible intervals + Brier/ECE calibration telemetry, quarantine/restore/dedupe/FTS5 repair reports, and trait-contradiction violation logs.

**Failure modes:** Malformed records, non-finite inputs, empty traits, or corrupt exported states raise `ValueError`.

**Invariant:** Pure Python stdlib + `marrow.*`, tamper detection strictly catches digest mismatches, single-source repetition yields sublinear corroboration gain, and identity forks/flips are flagged deterministically.
