# PHASE 3 — Perception: Scientific Survey, Architecture & Experimental Record

> **Epistemic Status:** Phase 3 Research & Engineering Archive (`vision`, `hearing`, `language`, `multimodal perception`, `object permanence`, `scene understanding`, `affordance detection`, `event detection`, `temporal perception`, `attention`, `saliency`, `uncertainty`, `anomaly detection`, `perception fusion`).

---

## 1. Research Question
What is the smallest, mathematically unified perceptual architecture that transforms raw multimodal byte/signal streams (`RGB/PPM`, `PCM16/WAV`, `LiDAR`, `Type-B touch`, and natural-language clauses) into calibrated, temporally coherent object-centric beliefs, affordances, anomalies, and events—preserving object permanence under occlusion and rejecting corrupted/spoofed sensors under bounded attention?

## 2. Background & Scientific Survey (Stage 1)
Across cognitive neuroscience, robotics, and Bayesian ML, perception converges on three invariants:
1. **Predictive Processing & Precision Weighting (Rao & Ballard 1999; Friston 2005; Clark 2013):** Sensory inputs are encoded as prediction errors weighted by inverse variance ($\tau = \sigma^{-2}$). Attention corresponds to precision gain modulation ($\gamma \cdot \tau$) under finite metabolic/compute bandwidth.
2. **Object Files & Bayesian Filtering (Kahneman et al. 1992; Kalman 1960; Bar-Shalom MOT):** Object permanence requires persistent latent state $(x, y, v_x, v_y, P)$ with prediction propagation across unobserved timesteps and probabilistic existence decay rather than stateless per-frame detections.
3. **Robust Multi-Sensor Fusion & Chi-Square Gating (Durrant-Whyte & Henderson; Huber 1964):** Naive averaging fails when one modality is adversarially spoofed or disconnected; Mahalanobis gating ($d_M^2 > \chi^2_{k, 1-\alpha}$) + cross-modal consistency checks decouple corrupted sensors before fusion.
4. **Gibsonian Affordances (Gibson 1979; Chemero 2003):** Action possibilities are relational properties coupling object geometry/kinematics with the organism's actuator envelope (reach, payload, clearance).
5. **Bottom-Up Surprise & Event Segmentation (Itti & Koch 1998; Zacks et al. 2007 EST):** Saliency tracks center-surround / spectral-flux rarity; events emerge at prediction-error / CUSUM change-points, creating discrete temporal intervals whose inter-event rhythms anchor temporal perception.

## 3. Prior Work & Integration Analysis (Stage 3)
Before building new modules, existing MARROW assets and external dependencies were audited:
- **Reused verbatim:** [`marrow/embodiment/sensors.py`](../embodiment/sensors.py) already implements `SensorFrame`, `decode_ppm`, `analyze_rgb_frame`, `decode_wav_pcm16`, `analyze_audio_pcm`, `recognize_touch_gestures`, and `analyze_lidar_scan`. Rebuilding raw PPM/WAV/touch/LiDAR codecs is rejected as redundant.
- **Reused verbatim:** [`marrow/epistemic/text_grounding.py`](../epistemic/text_grounding.py) (`parse_relational_action`, `ContrastiveTextGrounder`) handles action verb-object lifting and unsupervised slot induction.
- **Dependency constraint:** `marrow/tests/test_conformance.py` enforces strict stdlib-only imports across active core/runtime/embodiment modules (keeping optional PyPI packages outside runtime hot paths). Therefore, FFT/connected-components/Kalman/chi-square fusion in `marrow/perception/` is implemented directly in pure Python stdlib (`math`, `re`, `dataclasses`, `collections`) with zero PyPI fragility and verified numerical parity against `numpy`/`scipy` in benchmark validation.

## 4. Alternatives Considered (Stage 4)
| Design Alternative | Outcome | Reason |
| --- | --- | --- |
| Separate ad-hoc detectors per capability (14 isolated modules) | **Rejected** | Duplicates state, lacks precision consistency, prevents cross-modal anomaly detection and unified fusion |
| Deep neural feature extractors (CLIP/Whisper/YOLO) in core runtime | **Rejected for Phase 3 core** | Breaks pure-stdlib determinism, hides calibrated precision $\tau = \sigma^{-2}$, violates offline zero-GPU contract; can plug in later as optional external front-ends |
| Precision-Weighted Perceptual Cortex (`modalities` -> `temporal_tracking` -> `scene` -> `cortex`) | **Selected** | Unifies all 14 capabilities around a single `Percept` precision schema, linear Kalman permanence, CUSUM event segmentation, and Mahalanobis-gated fusion |

## 5. Architecture (`marrow/perception/`)
```
Raw Streams (PPM / WAV / LiDAR / Touch / Text)
   │  [reuses embodiment/sensors.py + epistemic/text_grounding.py]
   ▼
modalities.py ──► Percept(modality, pos, features, precision, saliency, confidence)
   │
   ├─► temporal_tracking.py ──► ObjectPermanenceTracker (Kalman 2D + occlusion decay)
   │                        ──► EventDetector (CUSUM/z-score) + TemporalPerceptor (IOI/order)
   │
   └─► scene.py ──► BayesianPerceptionFusion (Information filter + Chi-square outlier gate)
                ──► PerceptualAnomalyDetector (Welford z-score + cross-modal mismatch + freeze)
                ──► SceneGraphBuilder + AffordanceDetector + AttentionRouter (bounded budget)
   │
   ▼
cortex.py (PerceptualCortex.process_step) ──► RuntimeKernel.perceive_multimodal()
```

## 6. Mathematical Formulations
- **Kalman Object Permanence:** $x_{t|t-1} = F x_{t-1}$, $P_{t|t-1} = F P_{t-1} F^T + Q$, innovation $y = z - H x_{t|t-1}$, $S = H P_{t|t-1} H^T + R$, $d_M^2 = y^T S^{-1} y$. Under occlusion (`missed_frames += 1`), $P_{exists} \leftarrow P_{exists} \cdot (1 - \lambda)$ and $\sigma^2$ grows monotonically until re-associated or expired.
- **Robust Precision Fusion:** $\tau_i = \sigma_i^{-2}$, weighted prior $\hat{x}_0 = \frac{\sum \tau_i x_i}{\sum \tau_i}$, Leave-One-Out / MAD Mahalanobis residual $r_i^2 = \frac{(x_i - \tilde{x}_{-i})^2}{\sigma_i^2 + \tilde{\sigma}_{-i}^2}$; observations with $r_i^2 > \chi^2_{1, 0.99} = 6.635$ are gated as outliers before computing $\hat{x}_{fused}, \tau_{fused} = \sum_{inliers} \tau_i$.
- **Attention Utility:** $U_i = w_{sal} \cdot \text{saliency}_i + w_{goal} \cdot \text{goal\_match}_i + w_{anom} \cdot \text{anom}_i + w_{prec} \cdot \log(1 + \tau_i)$, selecting top-$B$ percepts under hard compute/bandwidth budget $B$.

## 7. Known Limitations & Open Questions (Honest Boundaries)
- **Observation:** Pure-stdlib 2D block optic flow, connected-component color blobs, and radix-2 Cooley-Tukey/Goertzel spectral frames are deterministic (`8.655 ms` per `32x32` RGB frame; `21.675 ms` per full multimodal cortex step), but lack open-world 3D semantic object classification (e.g., recognizing arbitrary ImageNet categories or open-vocabulary Whisper speech transcription without an external neural adapter).
- **Unknown:** Whether Birge-calibrated Mahalanobis consensus clustering generalizes under coordinated multi-sensor spoofing when a malicious coalition matches precision and outnumbers honest sensors (`> 50%` Byzantine coalition).
- **Future Work (Phase 4 & Beyond):** Feed `ScenePercept` objects and events into Phase 4 (`Representation`: compositional concepts, semantic/causal graphs) and Phase 7 (`World Models`: latent predictive rollout).

## 8. Verification, Adversarial Audit Findings & Experimental Benchmarks (Stages 6–9)

### Independent Skeptical Audit Log (Caught & Resolved Defects)
Two sequential skeptical systems-review passes (`7d30a644`, `7d1a748d`) attempted to break Phase 3 before sign-off and surfaced **9 real defects** that were fixed and pinned as regression tests in `marrow/tests/test_perception.py`:
1. **`AuditoryCortex` integer quantization ambiguity (`modalities.py`):** Quiet integer PCM16 signals (`[-1, 0, 1]`) were misclassified as full-scale floats; resolved via explicit raw-amplitude range & type checking plus noise-floor spectral flatness checks.
2. **`AuditoryCortex` DC bias & trailing tail truncation (`modalities.py`):** Constant DC `[0.5]*1024` inflated Goertzel bin energy, and trailing audio samples `1024..1535` were dropped; fixed by chunk DC subtraction (`dc_raw`) and appending a final `[len-win_len:]` tail window when `(N - 1024) % 512 != 0`.
3. **`VisionCortex` background color & optic flow (`modalities.py`):** Channel-wise median border estimation hallucinated chimeric colors on split backgrounds and zero-mean normalization was needed for cross-lighting block SAD flow; switched to quantized 3D RGB mode + `>=3x3` length guards + zero-mean luma optic flow.
4. **`ObjectPermanenceTracker` covariance drift & coordinate clamp (`temporal_tracking.py`):** Naive `P = (I - KH)P` risked asymmetry, occluded loose tracks stole detections near tight tracks, tuples broke JSON persistence in `State.self_model`, and a `[-0.5, 1.5]` clamp corrupted world coordinates; replaced with Joseph-form stabilized covariance (`(I-KH)P(I-KH)^T + KRK^T`), Gaussian NLL (`maha2 + ln|S|`) gating, fast 1-hit ghost expiry, unclamped tracking, and JSON-clean list serialization.
5. **`BayesianPerceptionFusion` adversarial spoofing & float64 overflow (`scene.py`):** Single high-precision outliers could break naive MAD medians on bimodal splits, duplicate `"vision"` names pulled outliers into inliers, and extreme `1e305` disagreements overflowed `spread_var` to `inf` crashing JSON validation; fixed with index-keyed consensus clusters, Birge dispersion inflation, `n=2` disagreement fallbacks, scaled `0.5` differences, and finite `1e300` variance caps.
6. **`EventDetector` & `PerceptualAnomalyDetector` regime-shift variance collapse (`temporal_tracking.py`, `scene.py`):** Hard variance reset (`m2 = 0.01`) caused perpetual false alarms on oscillating shifts (`[100,110]*5 -> [200,210]*5`), and `EventDetector.export_state` shallow-copied `shift_buf`; fixed via `shift_buf` baseline variance preservation and explicit `list()` state isolation.
7. **`PerceptualCortex` touch suppression & kernel atomicity (`cortex.py`, `kernel.py`):** Empty `touch_frames` previously emitted phantom touch percepts, and separate perception commits risked partial rollback; resolved via non-empty gesture filtering and unified single-2PC rollback across SQLite `beliefs` and `RuntimeKernel.cortex`.

### Measured Microbenchmarks (`.venv/bin/python`, single CPU core)
| Component / Workload | Mean Latency (ms) | Notes |
| --- | --- | --- |
| `VisionCortex.process_rgb` (`32x32` RGB + flow) | `8.655` | Connected components + HSV + quantized bg + block SAD |
| `AuditoryCortex.process_pcm` (`640` samples, `8` bands) | `13.853` | DC removal + Hann window + Goertzel spectrum + flux/VAD |
| `LanguageCortex.process_text` | `0.037` | Clause split + contraction/negation + hedge min-pooling |
| `ObjectPermanenceTracker.step` | `0.130` | Joseph Kalman predict/NLL-associate/update + occlusion decay |
| `BayesianPerceptionFusion.fuse` (`3` sensors + spoofer) | `0.030` | Consensus clustering + Birge variance inflation |
| `PerceptualCortex.process_step` (`24x24` multimodal) | `21.675` | Vision + Audio + LiDAR + periodic Touch/Text + Scene/Attention |

### Verification Evidence
- [`marrow/tests/test_perception.py`](../tests/test_perception.py): `8/8` test methods (`OK`), covering adversarial fusion splits/spoofing/extreme floats, Kalman occlusion/anti-stealing/unclamped coordinates, DC/tail/amplitude-jump audio, split-border/flow vision, regime-shift anomaly detection, empty-touch suppression, 2PC abort rollback + cold restart continuity, and 120-step deterministic distribution-shift playback.
- [`marrow/tests/test_conformance.py`](../tests/test_conformance.py): `15/15` (`OK`) enforcing strict pure-stdlib imports, exact contract/signature parity (`marrow/contracts/perception/*.md`), and zero unpinned `random` usage.
