# perception/modalities.py

**Purpose:** Provide pure-stdlib unimodal perceptual cortices for `vision`, `hearing`, and `language` plus canonical `Percept` extraction built atop `embodiment/sensors.py` and `epistemic/text_grounding.py`.

**Signature:**
- `Percept(modality, timestamp_ns, entity_id, pos, value, precision, saliency, confidence, features=..., provenance=...)`
- `VisionCortex(min_blob_pixels=4, color_distance_thresh=55.0)`
- `AuditoryCortex(sample_rate=16000, n_bands=8, onset_flux_thresh=0.18)`
- `LanguageCortex()`

**Inputs:** Raw RGB24/PPM buffers, PCM16/WAV audio buffers, and raw natural-language utterances.

**Outputs:** Stamped `Percept` objects and structured visual detections (connected components, optic-flow displacement, center-surround saliency, SNR precision), acoustic features (Hann-DFT band spectrum, spectral centroid, spectral flux onset, harmonic f0 pitch, SNR uncertainty), and semantic language frames (clauses, negation/quantifier scope, roles, modality certainty).

**Failure modes:** Malformed RGB/PPM dimensions, empty/non-finite PCM buffers, or non-string language inputs raise `ValueError`.

**Invariant:** Zero direct hardware mutation or non-stdlib dependencies; every extracted `Percept` carries calibrated inverse-variance `precision > 0` and bounded `confidence` in `[0, 1]`.
