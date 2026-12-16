# learning/parametric.py

**Purpose:** Provide pure-stdlib gradient-clipped online supervised learners, 2-layer tanh MLPs with EWC Fisher anchors, streaming K-Means clustering, self-supervised CPC encoders, multitask/transfer trunks, and Reptile meta-learning.

**Signature:**
- `OnlineLinearLearner(input_dim, output_dim=1, task="classification", lr=0.1, l2=1e-4, grad_clip=5.0, ewc_lambda=0.0)`
- `MLPNetwork(input_dim, hidden_dim=16, output_dim=1, task="classification", lr=0.05, l2=1e-4, grad_clip=5.0, seed=17)`
- `StreamingKMeans(n_clusters=4, dim=8, lr=0.2, seed=17)`
- `ContrastivePredictiveLearner(obs_dim, latent_dim=4, lr=0.05, l2=1e-4, seed=17)`
- `SharedTrunkMultitaskLearner(input_dim, hidden_dim=12, lr=0.05, l2=1e-4, seed=17)`
- `ReptileMetaLearner(input_dim, hidden_dim=8, output_dim=1, task="classification", meta_lr=0.3, inner_lr=0.1, inner_steps=5, seed=17)`

**Inputs:** Finite float feature vectors, sequence batches, supervised/unsupervised/meta-task datasets, and exported state dicts.

**Outputs:** Predicted labels/probabilities/latents, losses, EWC Fisher traces, and JSON-serializable states.

**Failure modes:** Non-finite numbers, boolean numerics, dimension mismatches, empty sample lists, unknown multitask keys, or invalid state dicts raise `ValueError` or `KeyError`.

**Invariant:** Pure Python stdlib + `marrow.core.rng.Rng`, clipped gradients, bounded activations, and deterministic seeded weights.
