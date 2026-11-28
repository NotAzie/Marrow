# config.py

**Purpose:** Carry the runtime settings the organism is started with, resolved once from the environment.

**Signature:** `settings(env=None) -> dict`

**Inputs:** `env` — a mapping of environment variables, defaulting to `os.environ`. The keys read are `MARROW_DATA`, `MARROW_SANDBOX`, `MARROW_SEED`, `MARROW_TICKS`.

**Outputs:** A dict with exactly `data_root` (str), `sandbox_root` (str), `seed` (int) and `ticks` (int >= 0). Roots default to `marrow/data/` and `marrow/workspace/`, seed to `DEFAULT_SEED` (7), ticks to `DEFAULT_TICKS` (10). `DEFAULT_DRIVES` is the drive vector the organism wakes with.

**Failure modes:** `MARROW_SEED` or `MARROW_TICKS` not an integer (ValueError naming the key); a root override that is empty or not a string (ValueError); `MARROW_TICKS < 0` (ValueError); `env` without `.get` (ValueError).

**Model:** this module reads the environment and nothing else. It creates no directories, touches no files, keeps no module-level cache and does no validation of the paths beyond non-emptiness, so two calls in one process with the same environment return equal dicts and a test that points `MARROW_DATA` at a temp dir is never fighting a memoised answer.

**Invariant:** Pure resolution. Same `env` in, same settings out, and calling `settings()` changes nothing on disk or in the environment.
