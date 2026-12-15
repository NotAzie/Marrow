# perception/scene.py

**Purpose:** Provide relational `scene understanding`, Gibsonian `affordance detection`, bandwidth-bounded `attention` + bottom-up Bayesian `saliency`, `perception fusion` with Mahalanobis chi-square outlier gating, and sequential/cross-modal `anomaly detection`.

**Signature:**
- `SceneGraphBuilder(near_dist=1.5)`
- `AffordanceDetector(reach_radius=1.2, safe_clearance=0.20)`
- `AttentionRouter(bandwidth_budget=8, sal_weight=0.45, goal_weight=0.35, anom_weight=0.55)`
- `BayesianPerceptionFusion(chi2_gate=6.635)`
- `PerceptualAnomalyDetector(z_thresh=3.2, freeze_window=5, cross_modal_z=3.0)`

**Inputs:** Tracked objects, multimodal `Percept` vectors with precisions, LiDAR obstacle clearances, top-down goal keywords, and time-series sensor streams.

**Outputs:** Attributed scene graphs (`near`, `approaching`, `occluded`, spatial order), per-object affordance scores, top-$B$ attended percepts, robust chi-square-gated fused estimates `(value, variance, inliers, rejected_outliers)`, and typed anomaly alerts (statistical spike, frozen/stuck sensor, cross-modal contradiction).

**Failure modes:** Empty measurement sets or non-positive precisions/variances raise `ValueError`.

**Invariant:** Corrupted/spoofed outlier modalities exceeding the chi-square gate are isolated before fusion so fused error remains bounded to inlier noise rather than scaling with outlier magnitude.
