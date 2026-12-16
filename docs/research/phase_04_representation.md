# PHASE 4 — Representation: Scientific Survey, Architecture & Experimental Record

> **Epistemic Status:** Phase 4 Research & Engineering Archive covering all 12 core representation frontiers (`concepts`, `symbols`, `embeddings`, `semantic graphs`, `episodic traces`, `procedural representations`, `hierarchical representations`, `causal graphs`, `latent spaces`, `abstractions`, `schemas`, `compositionality`).

---

## 1. Research Question
What is the smallest mathematically unified representational substrate that bridges continuous multimodal [`ScenePercept`](../../marrow/contracts/perception/cortex.md) streams with discrete compositional reasoning, causal inference, episodic retrieval, and hierarchical planning—eliminating brittle string-key silos while guaranteeing systematic algebraic generalization, invertibility, causal d-separation soundness, and bounded deterministic runtime?

---

## 2. Background & Scientific Survey (Stage 1)
Across cognitive science, neuro-symbolic AI, statistical learning, and formal knowledge representation, internal representation converges on four fundamental tensions:

1. **The Binding & Systematicity Problem (von der Malsburg 1981; Fodor & Pylyshyn 1988):**
   Pure unstructured embeddings (`bag-of-features`) suffer superposition catastrophe: `red cube + blue sphere` looks identical to `blue cube + red sphere`. Conversely, pure discrete symbols lack continuous similarity, gradient metrics, and noise tolerance. **Vector-Symbolic Architectures (VSA / Hyperdimensional Computing: Plate 1995 HRR; Kanerva 2009 MAP; Komer et al. 2019 Spatial Semantic Pointers SSP)** resolve both via high-dimensional near-orthogonal unit vectors equipped with:
   - invertible **role-filler binding** ($\otimes$), permutation for order sensitivity ($\rho^k$), and normalized **bundling** ($+$);
   - exact algebraic **unbinding** returning the nearest symbolic item in `SymbolTable` (`unbind(scene, ROLE_AGENT)`);
   - **Fractional Power Binding (SSP)** encoding continuous $2\text{D}$ spatial coordinates $(x, y) \mapsto X^x \odot Y^y$ smoothly inside compositional fixed-length vectors so spatial proximity translates monotonically into vector inner products.
2. **Conceptual Spaces & Dual Prototype-Exemplar Categorization (Gärdenfors 2000; Rosch 1975; Nosofsky 1986):**
   Concepts are neither raw string clusters (current `concepts.json` co-occurrence limitation) nor isolated black-box clusters. They are convex/Mahalanobis regions in quality dimensions $(\mu, \Sigma^{-1})$ coupled with representative exemplars and taxonomic subsumption (`is_a`), enabling calibrated graded membership $P(c \mid x)$ and out-of-distribution rejection.
3. **Graphical Knowledge, Hierarchy & Structural Causal Semantics (Minsky 1974; Pearl 2009; Geiger & Pearl Bayes-Ball 1998):**
   Relational knowledge graphs require typed directional multigraph semantics (`is_a`, `part_of`, `near`, `causes`), multi-level hierarchical containment (`primitive -> object -> composite/option -> abstract schema`), and exact graphical independence (**Bayes-Ball d-separation**) distinct from bare correlation edges.
4. **Schemas, Lifted Options & State Bisimulation (Minsky 1974; Schank 1977; Sutton, Precup & Singh 1999; Givan, Dean & Greig 2003; Li et al. 2006):**
   Procedural competence cannot hardcode ground literals (`"move a to b"`). Parameterized schemas declare typed slots (`?obj`, `?dst`), variable preconditions, expected latent deltas, invariants, and hierarchical decomposition, while behavioral **bisimulation / MDL equivalence classes** merge distinct perceptual states sharing identical transition/reward laws.

---

## 3. Prior Work & Integration Analysis (Stage 3)
Existing MARROW subsystems were audited so Phase 4 unifies and elevates rather than duplicates them:

| Existing Module | Retained Role | Phase 4 Gap Addressed |
| --- | --- | --- |
| [`marrow/perception/`](../../marrow/perception/__init__.py) | Multimodal `Percept`, Kalman `tracked_objects`, `SceneGraphBuilder`, `LanguageCortex` | Phase 4 consumes `ScenePercept` directly into persistent grounded `Symbol`s, VSA/SSP vectors, `Concept`s, `KnowledgeGraph`, and `EpisodicTraceStore` |
| [`marrow/memory/episodic.py`](../../marrow/memory/episodic.py), [`semantic.py`](../../marrow/memory/semantic.py), [`consolidate.py`](../../marrow/memory/consolidate.py) | Durable append-only log, sourced statement store, checkpointed term clustering | Extended (without breaking legacy APIs) with similarity-searchable continuous latent/VSA `EpisodicTraceStore`, typed relational `KnowledgeGraph`, and Gaussian prototype `ConceptSpace` |
| [`marrow/epistemic/abstraction.py`](../../marrow/epistemic/abstraction.py) | `MDLAbstractor`, `SkillInducer` (ground templates) | Wrapped for MDL feature selection; extended with bisimulation state-equivalence classes and typed variable-bound `ProceduralSchema` macros (`?x -> ?y`) |
| [`marrow/epistemic/causal.py`](../../marrow/epistemic/causal.py) | Interventional CMH/Fisher `CausalModel` + Z3 safety | Synced cleanly into `KnowledgeGraph` causal edges + Bayes-Ball graphical d-separation verification |
| [`marrow/epistemic/text_grounding.py`](../../marrow/epistemic/text_grounding.py) | Verb-role extraction & `ContrastiveTextGrounder` | Supplies initial action predicates & slots anchored into unified `SymbolTable` + `SchemaLibrary` |
| [`marrow/core/rng.py`](../../marrow/core/rng.py) | Single deterministic entropy boundary | Used for all Oja/random-projection initializations; symbol basis vectors derive deterministically via SHA-256 or seeded `Rng` |

**Dependency discipline:** Following [`tests/test_conformance.py`](../../marrow/tests/test_conformance.py), all core runtime representation modules in `marrow/representation/` remain strictly **pure Python stdlib** + `marrow.*`, with numerical parity (`Oja/PCA`, `VSA/SSP`, `Bayes-Ball`, `cholesky/cosine`) verified directly against `numpy`/`scipy`/`networkx` in benchmarks and tests.

---

## 4. Alternatives Considered (Stage 4)
| Alternative | Outcome | Rationale |
| --- | --- | --- |
| PyTorch neural Transformer / VAE trained offline | **Rejected for Phase 4 core** | Breaks pure-stdlib zero-GPU deterministic runtime contract, lacks explicit symbolic unbinding & guaranteed d-separation semantics, and is vulnerable to catastrophic interference without episodic/VSA structure |
| Bag-of-words / TF-IDF sparse dict similarity alone | **Rejected** | Fails compositional binding (`red cube + blue box` == `blue cube + red box`), lacks continuous latent metric projection and inverse reconstruction, cannot encode continuous coordinates smoothly |
| 3-Pillar Unified Neuro-Symbolic Representation (`spaces` + `graphs` + `schemas` -> `cortex`) | **Selected** | Unifies all 12 Phase 4 frontiers cleanly in pure stdlib, supports exact compositional unbinding, SSP spatial encoding, Bayes-Ball causal checks, bisimulation compression, and atomic `RuntimeKernel` state snapshots |

---

## 5. Architecture (`marrow/representation/`)
```
Phase 3 ScenePercept / Raw Text / Trajectory Transitions
   │
   ▼
spaces.py  ──► LatentSpace (streaming Oja/covariance projection + reconstruction OOD)
           ──► SymbolicSpace (MAP-VSA Hadamard + circular permutation + SSP continuous coords)
           ──► SymbolTable & ConceptSpace (bidirectional grounding + Mahalanobis prototypes + is_a)
   │
   ├──► graphs.py ──► KnowledgeGraph (typed semantic + causal + hierarchical multigraph + Bayes-Ball d-sep)
   │              ──► EpisodicTraceStore (similarity-indexed latent/VSA trajectory + subsequence search)
   │              ──► StateAbstractor (bisimulation equivalence classes + quantized latent codes)
   │
   └──► schemas.py ──► FrameSchema & SchemaLibrary (slot unification, defaults, expectation mismatch)
                   ──► ProceduralSchema & ProcedureInducer (parameterized ?var macros + invariants)
   │
   ▼
cortex.py (RepresentationCortex) ──► RuntimeKernel state snapshots / Phase 5+ Memory & Reasoning
```

---

## 6. Mathematical Formulations
- **Order-Sensitive MAP-VSA + SSP Spatial Encoding:**
  Atomic unit vectors $v_s \in \{-1/\sqrt{D}, +1/\sqrt{D}\}^D$ (`D=512`). Structured role-filler tuple $(r, x)$ binds via circular coordinate permutation $\rho$: $b(r, x) = \rho(v_r) \odot v_x$ (`v_a \otimes v_b \neq v_b \otimes v_a` when asymmetric, with exact unbinding $v_x \propto (\rho(v_r) \odot b) \cdot D$). Continuous $(x, y) \in \mathbb{R}^2$ encodes via phase-unitary Fractional Power Binding $\phi(x, y) = \mathcal{F}^{-1}(e^{i(x \omega_X + y \omega_Y)})$ (`D`-dim real Fourier basis pairs) so $\langle \phi(x_1, y_1), \phi(x_2, y_2) \rangle \approx \text{sinc}$-decaying isotropic spatial kernel.
- **Scale-Safe Streaming Welford Covariance + Orthogonal Subspace Iteration (`LatentSpace`):**
  *Design pivot validated by experiment:* Pure stochastic Oja/Sanger gradient descent (`overlap = 1.56 / 2.0` after 300 samples under decaying step sizes) was **replaced** with scale-normalized online Welford covariance $C_t / s^2$ (`half_d` diffs + dynamic `_cov_scale` preventing float64 overflow up to `[-1e308, +1e308]`) paired with 3 warm-started simultaneous orthogonal power iterations + Modified Gram-Schmidt ($W W^T = I_k$ to `1.110e-16`), reaching **`1.9698 / 2.0`** PCA subspace alignment with exact projection $z = W(x - \mu)$, reconstruction $\hat{x} = \mu + W^T z$, and residual OOD error $\|x - \hat{x}\|_2^2$.
- **Concept Prototype Membership & Precision (`ConceptSpace`):**
  For concept $c$ with scale-normalized diagonal Mahalanobis precision $\tau_{c,j} = (\sigma^2_{c,j} + \epsilon)^{-1}$, $d_M^2(x, c) = \sum_j \tau_{c,j} (x_j - \mu_{c,j})^2$, posterior confidence decays smoothly as $\exp(-\frac{1}{2d} d_M^2(x, c))$, plus taxonomic inheritance along `is_a` DAG edges and exemplar-centroid eviction.
- **Graphical Causal & Hierarchical Inference (`KnowledgeGraph`):**
  Full **Bayes-Ball** reachability (Shachter 1998) determines exact $X \perp\!\!\!\perp Y \mid Z$ in any learned causal DAG (`causal` edges only, handling colliders/v-structures vs chains/forks accurately) while hierarchical levels $L_0 \leftrightarrow L_1 \leftrightarrow L_2 \leftrightarrow L_3$ support upward compositional aggregation and downward instantiation.

---

## 7. Known Limitations & Honest Boundaries
- Pure-stdlib fixed-capacity VSA ($D=512$) experiences predictable SNR superposition interference $\approx O(\sqrt{K/D})$ when bundling dozens ($K > 20$) of dense equal-weight facts into a single flat vector without structured graph decomposition (mitigated by `KnowledgeGraph` + `EpisodicTraceStore` exact symbolic storage).
- Linear covariance subspace iteration captures linear correlations efficiently (`0.065 ms`); capturing strongly curved non-linear image manifolds requires multi-layer neural encoders plugged in externally (Phase 4 provides the clean linear + VSA + graphical representational substrate).
- Phase 4 representation synthesis is strictly deterministic given seed/inputs, verified on perceptual, structured, graphical, and procedural domains until Phase 5–9 closed-loop memory & reasoning execution.

---

## 8. Verification, Adversarial Audit Findings & Experimental Benchmarks (Stages 6–9)

### Independent Skeptical Audit Log (Negative Results & Resolved Defects)
Two sequential skeptical systems audits (`0be41bc4`) probed every module and surfaced concrete mathematical, schema, and transactional bugs that were eliminated and pinned in [`marrow/tests/test_representation.py`](../../marrow/tests/test_representation.py):
1. **Rejected Oja GHA in `LatentSpace` (`spaces.py`):** Stochastic Sanger Oja lagged at `1.56 / 2.0` SVD alignment after 300 observations; replaced with scale-normalized Welford scatter covariance + 3-step simultaneous orthogonal power iteration (`1.9698 / 2.0` alignment, `ortho_err = 1.110e-16`), and added dynamic `half_d` `_cov_scale` + `load_state` shape/finite validation so `[-1e308, +1e308]` & `2e305` never overflow or poison `_W`.
2. **`ConceptSpace`, `SymbolicSpace` & `SymbolTable` edge bugs (`spaces.py`):** Fixed `NaN`/`inf` `min_variance` acceptance, exemplar eviction & `_mahal_sq` `1e305`/`[-1e308, +1e308]` `OverflowError`, `load_state` empty `exemplars: []` crash, `bool` weights / negative `top_k` / silent `grid_steps` clamping / `_vocab` mutation in `SymbolicSpace`, and orphan alias/referent keys in `SymbolTable`.
3. **`KnowledgeGraph`, `EpisodicTraceStore` & `StateAbstractor` (`graphs.py`):** Fixed overlapping `(xs & ys) - zs` Bayes-Ball boundary condition, atomic snapshot rollback in `sync_causal_edges`, DAG cycle enforcement in `load_state`, `reward=NaN`/`bool` vector validation in `EpisodicTraceStore`, and tuple->list JSON nativeness, mixed dict keys, `1e308` ULP bucketing, `tv_thresh=NaN` rejection, and all-pairs clique compatibility in `StateAbstractor`.
4. **`FrameSchema`, `ProceduralSchema` & `ProcedureInducer` (`schemas.py`):** Added constraint op/arity checks, strict missing-key `unknown_type` detection, `None` attribute safety, 4-tuple `has_state` precondition checks forwarded via `SchemaLibrary.match(..., state_facts=...)`, injective verb+arg procedure naming (`pick_up(?x0)->move_to(?x1)`), solved-only outcome selection, blank-action filtering, `min_entities` validation, and `parse_connect_ports` lifting (`"connect bat_1 anode to bulb_1 cathode"` + `"verify bat_1 bulb_1"` sharing `['?x0', '?x1']`).
5. **Atomicity & `RuntimeKernel` 2PC Persistence (`cortex.py`, `kernel.py`):** Snapshot rollback added to `encode_scene`, `ingest_episode`, and `load_state`; added atomic `RuntimeKernel.ingest_episode_rep` & `register_schema_rep` so procedures/schemas/episodic traces survive `perceive_multimodal` and cold restarts, and patched `load_or_init_state` to rewrite quarantined corrupt `rep_state` cleanly on disk.

### Measured Parity & Performance Benchmarks (`.venv/bin/python`)
| Benchmark / Differential Check | Measured Result | Verification Target |
| --- | --- | --- |
| `LatentSpace` vs exact `np.linalg.svd` (8D->2D, `N=300`) | `overlap = 1.969802 / 2.0`, `ortho_err = 1.110e-16` | Orthonormal principal subspace recovery |
| `SymbolicSpace` MAP inverse & 2-object SSP localization (`D=512`) | `map_cos = 1.000000`, `ssp_err = 0.0099` | Invertible compositional & metric binding |
| `KnowledgeGraph.is_d_separated` vs `networkx.is_d_separator` | `300/300` exact (`100` random 8-node DAGs) | Pearl Bayes-Ball causal graphical soundness |
| `LatentSpace.observe` (12D->6D) | `0.065 ms` / step | Scale-safe Welford covariance + QR |
| `SymbolicSpace` role-bind + SSP + bundle + unbind | `3.294 ms` / step | Compositional scene encoding |
| `KnowledgeGraph.is_d_separated` (10-node causal DAG) | `0.022 ms` / query | Exact causal separation check |
| `RepresentationCortex.encode_scene` (end-to-end) | `3.608 ms` / step | Full neuro-symbolic step + bisimulation |

### Verification Evidence
- [`marrow/tests/test_representation.py`](../../marrow/tests/test_representation.py): `7/7` comprehensive suites (`OK`).
- [`marrow/tests/test_conformance.py`](../../marrow/tests/test_conformance.py): `15/15` (`OK`) enforcing strict pure-stdlib imports, exact signatures across `representation/*.py`, contracts (`contracts/representation/*.md`), and zero unpinned randomness.
