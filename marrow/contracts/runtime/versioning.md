# runtime/versioning.py

**Purpose:** Provide semantic versioning, schema migration, optimistic CAS updates, and structural state diffs.

**Signature:**
- `parse_semver(version)`
- `compatible_version(requirement, actual)`
- `state_digest(state_or_dict)`
- `diff_states(before, after)`
- `migrate_state_payload(payload, target_version=STATE_SCHEMA_VERSION, migrations=None)`
- `compare_and_swap(read_fn, write_fn, expected_digest, updater)`

**Inputs:** Version strings, `State` instances or dicts, JSON payloads, and CAS accessor functions.

**Outputs:** Canonical SHA-256 digests, structural diffs, migrated `State` objects, and CAS commit dicts.

**Failure modes:** Malformed semver strings, missing state fields, or unsupported future schemas raise `ValueError`.

**Invariant:** `state_digest` is deterministic and canonical over JSON-native fields; CAS rejects stale digests without writing.
