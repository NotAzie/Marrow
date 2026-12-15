# perception/temporal_tracking.py

**Purpose:** Maintain Kalman-filtered `object permanence` under visual occlusion, CUSUM/z-score multimodal `event detection`, and inter-event interval / ordering / periodicity estimation (`temporal perception`).

**Signature:**
- `ObjectPermanenceTracker(process_noise=0.05, meas_noise=0.15, gate_chi2=9.21, existence_decay=0.12, max_missed=10)`
- `EventDetector(cusum_thresh=3.0, drift=0.5, z_onset_thresh=2.8)`
- `TemporalPerceptor(simultaneous_ns=20000000, max_events=256)`

**Inputs:** Timed sequences of detected `(x, y)` visual/spatial observations, multimodal feature streams, and detected event timestamps.

**Outputs:** Persistent tracked objects retaining identity, velocity, inflated covariance, and decaying existence probability across occluded frames; discrete onset/offset events; and temporal relations (`before`, `after`, `simultaneous`), durations, and periodicity/IOI estimates.

**Failure modes:** Negative timestamps, non-finite coordinates, or invalid hyperparameters raise `ValueError`.

**Invariant:** Tracked objects never instantaneously vanish on single-frame occlusion (`P(exists)` decays smoothly and variance grows monotonically with `missed_frames`), and re-association preserves prior track IDs within the Mahalanobis gate.
