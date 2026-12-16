# representation/spaces.py

**Purpose:** Provide distributed `embeddings`, Sanger-Oja incremental `latent spaces`, order-sensitive + SSP continuous `SymbolicSpace` (`compositionality`), grounded `SymbolTable` (`symbols`), and Mahalanobis prototype/exemplar `ConceptSpace` (`concepts`).

**Signature:**
- `LatentSpace(input_dim=16, latent_dim=4, lr=0.05)`
- `SymbolicSpace(dim=512, seed=17)`
- `SymbolTable()`
- `ConceptSpace(latent_dim=4, min_variance=0.02)`

**Inputs:** Numeric feature/percept vectors, continuous `(x, y)` coordinates, discrete symbol tokens, and conceptual attribute tuples with confidence weights.

**Outputs:** Normalized latent vectors `z`, reconstructions `x_hat` + OOD residual error, invertible role-bound VSA/SSP compositional vectors, algebraic query matches, bidirectional grounded `Symbol` records, and graded concept taxonomy memberships.

**Failure modes:** Dimension mismatches, non-finite vectors, zero-dimension hyperparameters, or empty symbol names raise `ValueError`.

**Invariant:** Deterministic given seed and inputs; `SymbolicSpace` binding + unbinding recovers clean fillers without permutation-symmetry confusion (`bind_role(A, B) != bind_role(B, A)`), and `export_state`/`load_state` emit strictly JSON-native structures.
