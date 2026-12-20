"""Distributed `embeddings`, Sanger-Oja `latent spaces`, MAP/SSP `compositionality`, grounded `symbols`, and Mahalanobis `concepts`. Contract: contracts/representation/spaces.md"""

import hashlib
import math
from marrow.core.rng import Rng


def _is_num(val):
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _check_vec(vec, expected_dim=None, name="vector"):
    if not isinstance(vec, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple")
    if expected_dim is not None and len(vec) != expected_dim:
        raise ValueError(f"{name} dimension mismatch: expected {expected_dim}, got {len(vec)}")
    out = []
    for x in vec:
        if not _is_num(x):
            raise ValueError(f"{name} elements must be finite non-bool numbers")
        out.append(float(x))
    return out


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm2(a):
    return math.sqrt(sum(x * x for x in a))


def _cosine(a, b):
    na = _norm2(a)
    nb = _norm2(b)
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    return max(-1.0, min(1.0, _dot(a, b) / (na * nb)))


class LatentSpace:
    """Streaming Sanger-GHA / normalized Oja incremental linear subspace manifold with OOD reconstruction residual."""

    def __init__(self, input_dim=16, latent_dim=4, lr=0.05):
        if isinstance(input_dim, bool) or isinstance(latent_dim, bool) or isinstance(lr, bool):
            raise ValueError("LatentSpace parameters must not be bool")
        d_in = int(input_dim)
        d_lat = int(latent_dim)
        eta = float(lr)
        if d_in < 1 or d_lat < 1 or d_lat > d_in or eta <= 0.0 or not math.isfinite(eta):
            raise ValueError("require 1 <= latent_dim <= input_dim and finite lr > 0")
        self.input_dim = d_in
        self.latent_dim = d_lat
        self.lr = eta
        self._n = 0
        self._cov_scale = 1.0
        self._mean = [0.0] * d_in
        self._m2 = [0.0] * d_in
        self._cov_m2 = [[0.0] * d_in for _ in range(d_in)]
        self._W = self._init_orthonormal(d_lat, d_in)

    @staticmethod
    def _init_orthonormal(rows, cols, seed=42):
        rng = Rng(seed)
        basis = []
        for r in range(rows):
            v = [rng.float(-1.0, 1.0) for _ in range(cols)]
            for b in basis:
                proj = _dot(v, b)
                v = [v[j] - proj * b[j] for j in range(cols)]
            nrm = _norm2(v)
            if nrm <= 1e-12:
                v = [1.0 if j == r else 0.0 for j in range(cols)]
                for b in basis:
                    proj = _dot(v, b)
                    v = [v[j] - proj * b[j] for j in range(cols)]
                nrm = max(1e-12, _norm2(v))
            basis.append([x / nrm for x in v])
        return basis

    def _orthonormalize(self):
        basis = []
        for r in range(self.latent_dim):
            v = list(self._W[r])
            for b in basis:
                proj = _dot(v, b)
                v = [v[j] - proj * b[j] for j in range(self.input_dim)]
            nrm = _norm2(v)
            if nrm <= 1e-12:
                # Re-seed orthogonal fallback row deterministically
                for c in range(self.input_dim):
                    cand = [1.0 if j == c else 0.0 for j in range(self.input_dim)]
                    for b in basis:
                        p = _dot(cand, b)
                        cand = [cand[j] - p * b[j] for j in range(self.input_dim)]
                    cn = _norm2(cand)
                    if cn > 1e-6:
                        v = [x / cn for x in cand]
                        nrm = 1.0
                        break
            else:
                v = [x / nrm for x in v]
            basis.append(v)
        self._W = basis

    def encode(self, vec):
        """Project input vector `vec` into `latent_dim` coordinates."""
        x = _check_vec(vec, self.input_dim, "vec")
        half_c = [0.5 * x[j] - 0.5 * self._mean[j] for j in range(self.input_dim)]
        out = []
        for i in range(self.latent_dim):
            hd = _dot(self._W[i], half_c)
            if not math.isfinite(hd) or abs(hd) > 4e307:
                out.append(math.copysign(1e300, hd) if hd != 0.0 else 0.0)
            else:
                v = 2.0 * hd
                out.append(max(-1e300, min(1e300, v)))
        return out

    def decode(self, z):
        """Reconstruct `input_dim` vector from latent coordinates `z`."""
        zv = _check_vec(z, self.latent_dim, "z")
        out = list(self._mean)
        for i in range(self.latent_dim):
            zi = zv[i]
            wi = self._W[i]
            for j in range(self.input_dim):
                val = 0.5 * out[j] + 0.5 * (zi * wi[j])
                if not math.isfinite(val) or abs(val) > 4e307:
                    out[j] = math.copysign(1e300, val) if val != 0.0 else 0.0
                else:
                    out[j] = max(-1e300, min(1e300, 2.0 * val))
        return out

    @staticmethod
    def _sq_dist(a, b):
        half = [abs(0.5 * u - 0.5 * v) for u, v in zip(a, b)]
        mx = max(half) if half else 0.0
        if not math.isfinite(mx) or mx > 1e149:
            return 1e300
        return sum((2.0 * h) * (2.0 * h) for h in half)

    def reconstruction_error(self, vec):
        """Compute squared L2 reconstruction residual `||x - decode(encode(x))||_2^2`."""
        x = _check_vec(vec, self.input_dim, "vec")
        x_hat = self.decode(self.encode(x))
        return self._sq_dist(x, x_hat)

    def observe(self, vec):
        """Update exact scale-safe Welford covariance and warm-started orthogonal subspace iteration; return diagnostics."""
        x = _check_vec(vec, self.input_dim, "vec")
        d_in = self.input_dim
        half_old = [0.5 * x[j] - 0.5 * self._mean[j] for j in range(d_in)]
        new_n = self._n + 1
        w_prev = (new_n - 1.0) / new_n
        w_cur = 1.0 / new_n
        new_mean = [w_prev * self._mean[j] + w_cur * x[j] for j in range(d_in)]
        half_new = [0.5 * x[j] - 0.5 * new_mean[j] for j in range(d_in)]

        max_h = max([abs(v) for v in half_old] + [abs(v) for v in half_new] + [0.0])
        new_scale = self._cov_scale
        if not math.isfinite(max_h) or max_h > 1e100 * self._cov_scale:
            new_scale = max(self._cov_scale, max_h if math.isfinite(max_h) else 1e300, 1.0)
        ratio_sq = (self._cov_scale / new_scale) ** 2 if new_scale != self._cov_scale else 1.0

        decay = 1.0 - min(0.01, self.lr * 0.02) if self._n >= 40 else 1.0
        inv_s = 1.0 / new_scale
        scaled_old = [v * inv_s for v in half_old]
        scaled_new = [v * inv_s for v in half_new]

        self._n = new_n
        self._cov_scale = new_scale
        self._mean = new_mean
        for j in range(d_in):
            self._m2[j] = self._m2[j] * ratio_sq * decay + 4.0 * scaled_old[j] * scaled_new[j]
        for i in range(d_in):
            oi = scaled_old[i]
            row_i = self._cov_m2[i]
            for j in range(i, d_in):
                v = row_i[j] * ratio_sq * decay + 4.0 * oi * scaled_new[j]
                row_i[j] = v
                self._cov_m2[j][i] = v

        if self._n >= 2:
            trace = sum(max(0.0, self._cov_m2[j][j]) for j in range(d_in))
            if trace > 1e-18 and math.isfinite(trace):
                inv_tr = 1.0 / trace
                for _ in range(3):
                    W_next = []
                    for r in range(self.latent_dim):
                        wr = self._W[r]
                        W_next.append([
                            0.1 * wr[j] + inv_tr * sum(self._cov_m2[j][c] * wr[c] for c in range(d_in))
                            for j in range(d_in)
                        ])
                    self._W = W_next
                    self._orthonormalize()
        z = self.encode(x)
        x_hat = self.decode(z)
        recon_err = self._sq_dist(x, x_hat)
        return {"z": z, "recon_error": recon_err, "n": self._n}

    def similarity(self, vec_a, vec_b):
        """Cosine similarity between two inputs inside learned latent space."""
        return _cosine(self.encode(vec_a), self.encode(vec_b))

    def export_state(self):
        return {
            "input_dim": self.input_dim,
            "latent_dim": self.latent_dim,
            "lr": self.lr,
            "n": self._n,
            "cov_scale": self._cov_scale,
            "mean": list(self._mean),
            "m2": list(self._m2),
            "cov_m2": [list(r) for r in self._cov_m2],
            "W": [list(r) for r in self._W],
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        if int(data.get("input_dim", self.input_dim)) != self.input_dim or int(data.get("latent_dim", self.latent_dim)) != self.latent_dim:
            raise ValueError("LatentSpace dimensions do not match checkpoint")
        n_val = int(data.get("n", 0))
        cscale = float(data.get("cov_scale", 1.0))
        if isinstance(data.get("n", 0), bool) or n_val < 0 or not _is_num(cscale) or cscale <= 0.0:
            raise ValueError("invalid LatentSpace state counters")
        mean = _check_vec(data.get("mean", self._mean), self.input_dim, "mean")
        m2 = _check_vec(data.get("m2", self._m2), self.input_dim, "m2")
        cov_raw = data.get("cov_m2", self._cov_m2)
        if not isinstance(cov_raw, list) or len(cov_raw) != self.input_dim:
            raise ValueError("invalid cov_m2 shape")
        cov_m2 = [_check_vec(r, self.input_dim, "cov_m2_row") for r in cov_raw]
        w_raw = data.get("W", self._W)
        if not isinstance(w_raw, list) or len(w_raw) != self.latent_dim:
            raise ValueError("invalid W shape")
        W = [_check_vec(r, self.input_dim, "W_row") for r in w_raw]
        self._n = n_val
        self._cov_scale = cscale
        self._mean = mean
        self._m2 = m2
        self._cov_m2 = cov_m2
        self._W = W
        needs_ortho = False
        for i, row_i in enumerate(self._W):
            if abs(sum(v * v for v in row_i) - 1.0) > 1e-10:
                needs_ortho = True
                break
            for j in range(i):
                if abs(sum(a * b for a, b in zip(row_i, self._W[j]))) > 1e-10:
                    needs_ortho = True
                    break
            if needs_ortho:
                break
        if needs_ortho:
            self._orthonormalize()


class SymbolicSpace:
    """Order-sensitive MAP-VSA + Fourier Spatial Semantic Pointers (SSP) for invertible compositional vectors."""

    def __init__(self, dim=512, seed=17):
        if isinstance(dim, bool) or isinstance(seed, bool) or int(dim) < 32 or int(dim) % 2 != 0:
            raise ValueError("dim must be an even integer >= 32")
        self.dim = int(dim)
        self.seed = int(seed)
        self._scale = math.sqrt(float(self.dim))
        self._inv_scale = 1.0 / self._scale
        self._vocab = {}
        # Deterministic orthogonal SSP phase frequencies (in [-pi, pi]) for (x, y) fractional power binding
        rng = Rng(self.seed + 997)
        half = self.dim // 2
        self._fx = [rng.float(-math.pi, math.pi) for _ in range(half)]
        self._fy = [rng.float(-math.pi, math.pi) for _ in range(half)]

    def _make_symbol_vec(self, key):
        out = []
        block_idx = 0
        while len(out) < self.dim:
            digest = hashlib.sha256(f"{self.seed}:{key}:{block_idx}".encode("utf-8")).digest()
            for byte in digest:
                for bit in range(8):
                    if len(out) >= self.dim:
                        break
                    out.append(self._inv_scale if ((byte >> bit) & 1) else -self._inv_scale)
                if len(out) >= self.dim:
                    break
            block_idx += 1
        return out

    def symbol(self, name):
        """Return deterministic normalized bipolar basis vector `{-1/sqrt(D), +1/sqrt(D)}^D` for `name`."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("symbol name must be a non-empty str")
        key = name.strip()
        vec = self._vocab.get(key)
        if vec is not None:
            return list(vec)
        out = self._make_symbol_vec(key)
        self._vocab[key] = out
        return list(out)

    def normalize(self, vec):
        """Return unit L2 vector (or zero vector if norm == 0)."""
        v = _check_vec(vec, self.dim, "vec")
        nrm = _norm2(v)
        if nrm <= 1e-15:
            return [0.0] * self.dim
        return [x / nrm for x in v]

    def similarity(self, vec_a, vec_b):
        """Cosine similarity in `[-1, 1]`."""
        return _cosine(_check_vec(vec_a, self.dim, "vec_a"), _check_vec(vec_b, self.dim, "vec_b"))

    def permute(self, vec, shifts=1):
        """Circular coordinate permutation preserving unit norm and encoding order/role non-commutativity."""
        v = _check_vec(vec, self.dim, "vec")
        k = int(shifts) % self.dim
        if k == 0:
            return list(v)
        return v[-k:] + v[:-k]

    def bind(self, vec_a, vec_b):
        """Invertible scaled Hadamard MAP binding `sqrt(D) * (a * b)` preserving unit norm for basis vectors."""
        a = _check_vec(vec_a, self.dim, "vec_a")
        b = _check_vec(vec_b, self.dim, "vec_b")
        s = self._scale
        return [s * x * y for x, y in zip(a, b)]

    def unbind(self, composite, key):
        """Algebraic unbinding (exact inverse for MAP bipolar keys)."""
        return self.bind(composite, key)

    def bind_role(self, role_name, filler_vec, order=1):
        """Non-commutative role-filler binding (`permute(symbol(role), order) (*) filler`)."""
        role_p = self.permute(self.symbol(role_name), shifts=int(order))
        return self.bind(role_p, filler_vec)

    def unbind_role(self, composite, role_name, order=1):
        """Recover filler bound to `role_name` at permutation `order`."""
        role_p = self.permute(self.symbol(role_name), shifts=int(order))
        return self.unbind(composite, role_p)

    def bundle(self, vectors, weights=None):
        """Normalized superposition of component vectors."""
        vecs = [_check_vec(v, self.dim, "bundle_item") for v in (vectors or [])]
        if not vecs:
            raise ValueError("vectors must be non-empty")
        if weights is not None:
            if len(weights) != len(vecs):
                raise ValueError("weights length must match vectors")
            ws = []
            for w in weights:
                if not _is_num(w):
                    raise ValueError("weights must be finite non-bool scalars")
                ws.append(float(w))
        else:
            ws = [1.0] * len(vecs)
        acc = [0.0] * self.dim
        for v, w in zip(vecs, ws):
            for i in range(self.dim):
                acc[i] += w * v[i]
        return self.normalize(acc)

    def encode_pos(self, x, y, scale=2.5):
        """Fourier Spatial Semantic Pointer unitary phase vector for continuous 2D coordinate `(x, y)`."""
        if not (_is_num(x) and _is_num(y) and _is_num(scale)):
            raise ValueError("x, y, and scale must be finite scalars")
        xf, yf, sc = float(x), float(y), float(scale)
        amp = math.sqrt(2.0 / self.dim)
        out = [0.0] * self.dim
        for k in range(self.dim // 2):
            ang = sc * (xf * self._fx[k] + yf * self._fy[k])
            out[2 * k] = amp * math.cos(ang)
            out[2 * k + 1] = amp * math.sin(ang)
        return out

    def query_closest(self, probe_vec, candidates=None, top_k=5):
        """Return nearest candidate symbols sorted by cosine similarity descending (pure read-only on vocab)."""
        pv = _check_vec(probe_vec, self.dim, "probe_vec")
        if isinstance(top_k, bool) or int(top_k) < 1:
            raise ValueError("top_k must be integer >= 1")
        pool = list(candidates) if candidates is not None else sorted(self._vocab.keys())
        scored = []
        for sym_name in pool:
            if not isinstance(sym_name, str) or not sym_name.strip():
                raise ValueError("candidate symbol must be non-empty str")
            key = sym_name.strip()
            sv = self._vocab.get(key) or self._make_symbol_vec(key)
            scored.append((_cosine(pv, sv), key))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [{"symbol": name, "similarity": round(sim, 6)} for sim, name in scored[: int(top_k)]]

    def decode_pos(self, vec, x_range=(0.0, 1.0), y_range=(0.0, 1.0), grid_steps=17, scale=2.5):
        """Coarse-to-fine continuous coordinate decoding from noisy SSP spatial vector."""
        pv = _check_vec(vec, self.dim, "vec")
        if isinstance(grid_steps, bool) or int(grid_steps) < 2:
            raise ValueError("grid_steps must be integer >= 2")
        x0, x1 = float(x_range[0]), float(x_range[1])
        y0, y1 = float(y_range[0]), float(y_range[1])
        if not (_is_num(x0) and _is_num(x1) and _is_num(y0) and _is_num(y1) and _is_num(scale)):
            raise ValueError("ranges and scale must be finite scalars")
        steps = int(grid_steps)
        best_sim = -2.0
        best_xy = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        for iy in range(steps):
            yy = y0 + (y1 - y0) * (iy / (steps - 1))
            for ix in range(steps):
                xx = x0 + (x1 - x0) * (ix / (steps - 1))
                sim = _cosine(pv, self.encode_pos(xx, yy, scale=scale))
                if sim > best_sim:
                    best_sim = sim
                    best_xy = (xx, yy)
        # Local coordinate polish around best grid cell
        dx = (x1 - x0) / max(1, steps - 1)
        dy = (y1 - y0) / max(1, steps - 1)
        bx, by = best_xy
        for _ in range(3):
            for ox in (-dx * 0.5, 0.0, dx * 0.5):
                for oy in (-dy * 0.5, 0.0, dy * 0.5):
                    cx, cy = bx + ox, by + oy
                    sim = _cosine(pv, self.encode_pos(cx, cy, scale=scale))
                    if sim > best_sim:
                        best_sim = sim
                        bx, by = cx, cy
            dx *= 0.5
            dy *= 0.5
        return {"x": bx, "y": by, "similarity": best_sim}

    def export_state(self):
        return {"dim": self.dim, "seed": self.seed, "vocab_keys": sorted(self._vocab.keys())}

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        if int(data.get("dim", self.dim)) != self.dim or int(data.get("seed", self.seed)) != self.seed:
            raise ValueError("SymbolicSpace dim/seed mismatch")
        self._vocab = {}
        for k in data.get("vocab_keys", []):
            self.symbol(str(k))


class SymbolTable:
    """Bidirectional grounded registry linking discrete symbol IDs, aliases, types, and perceptual referents."""

    def __init__(self):
        self._symbols = {}
        self._aliases = {}
        self._by_referent = {}

    def intern(self, name, sym_type="entity", arity=0, referent_id=None, aliases=(), metadata=None):
        """Register or update canonical symbol record; resolve alias redirects and clean stale referents."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("symbol name must be non-empty str")
        raw = name.strip()
        canon = self._aliases.get(raw, raw)
        rec = self._symbols.get(canon)
        if rec is None:
            rec = {
                "name": canon,
                "sym_type": str(sym_type),
                "arity": int(arity),
                "referent_id": str(referent_id) if referent_id is not None else None,
                "aliases": [],
                "metadata": dict(metadata or {}),
                "count": 1,
            }
            self._symbols[canon] = rec
        else:
            rec["count"] += 1
            if referent_id is not None:
                old_ref = rec["referent_id"]
                new_ref = str(referent_id)
                if old_ref is not None and old_ref != new_ref and self._by_referent.get(old_ref) == canon:
                    del self._by_referent[old_ref]
                rec["referent_id"] = new_ref
            if metadata:
                rec["metadata"].update(dict(metadata))
        if rec["referent_id"] is not None:
            self._by_referent[rec["referent_id"]] = canon
        for al in aliases:
            al_s = str(al).strip()
            if al_s and al_s != canon:
                # If alias was previously interned as a standalone symbol, merge and drop orphan
                if al_s in self._symbols:
                    old_sym = self._symbols.pop(al_s)
                    rec["count"] += old_sym.get("count", 0)
                    for k_m, v_m in (old_sym.get("metadata") or {}).items():
                        rec["metadata"].setdefault(k_m, v_m)
                    old_ref2 = old_sym.get("referent_id")
                    if old_ref2 is not None and self._by_referent.get(old_ref2) == al_s:
                        if rec["referent_id"] is None:
                            rec["referent_id"] = old_ref2
                            self._by_referent[old_ref2] = canon
                        else:
                            del self._by_referent[old_ref2]
                    for sub_al in (old_sym.get("aliases") or []):
                        self._aliases[sub_al] = canon
                        if sub_al not in rec["aliases"] and sub_al != canon:
                            rec["aliases"].append(sub_al)
                self._aliases[al_s] = canon
                if al_s not in rec["aliases"]:
                    rec["aliases"].append(al_s)
        return dict(rec)

    def resolve(self, name):
        """Resolve symbol or alias name to its canonical record or None."""
        key = str(name).strip()
        canon = self._aliases.get(key, key)
        rec = self._symbols.get(canon)
        return dict(rec) if rec is not None else None

    def by_referent(self, referent_id):
        """Lookup canonical symbol grounded to a perceptual/world referent id."""
        canon = self._by_referent.get(str(referent_id))
        return dict(self._symbols[canon]) if canon and canon in self._symbols else None

    def all_names(self):
        return sorted(self._symbols.keys())

    def export_state(self):
        return {
            "symbols": {k: dict(v, aliases=list(v["aliases"]), metadata=dict(v["metadata"])) for k, v in self._symbols.items()},
            "aliases": dict(self._aliases),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        self._symbols = {}
        self._aliases = {str(k): str(v) for k, v in (data.get("aliases") or {}).items()}
        self._by_referent = {}
        for k, v in (data.get("symbols") or {}).items():
            rec = {
                "name": str(v["name"]),
                "sym_type": str(v.get("sym_type", "entity")),
                "arity": int(v.get("arity", 0)),
                "referent_id": v.get("referent_id"),
                "aliases": list(v.get("aliases") or []),
                "metadata": dict(v.get("metadata") or {}),
                "count": int(v.get("count", 1)),
            }
            self._symbols[str(k)] = rec
            if rec["referent_id"] is not None:
                self._by_referent[str(rec["referent_id"])] = str(k)


class ConceptSpace:
    """Dual prototype-exemplar conceptual space with regularized Mahalanobis precision and taxonomic `is_a` links."""

    def __init__(self, latent_dim=4, min_variance=0.02):
        if isinstance(latent_dim, bool) or int(latent_dim) < 1 or not _is_num(min_variance) or float(min_variance) <= 0.0:
            raise ValueError("invalid ConceptSpace parameters")
        self.latent_dim = int(latent_dim)
        self.min_variance = float(min_variance)
        self._concepts = {}

    def _creates_cycle(self, child, parent):
        cur = parent
        seen = set()
        while cur is not None and cur not in seen:
            if cur == child:
                return True
            seen.add(cur)
            rec = self._concepts.get(cur)
            cur = rec["parent"] if rec else None
        return False

    def observe_example(self, name, vec, attributes=None, parent=None, weight=1.0):
        """Update concept prototype `(mean, m2)` and exemplar buffer in `latent_dim` metric space."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("concept name must be non-empty str")
        if not _is_num(weight) or float(weight) <= 0.0:
            raise ValueError("weight must be finite > 0")
        xv = _check_vec(vec, self.latent_dim, "vec")
        cname = name.strip()
        if parent is not None:
            pname = str(parent).strip()
            if pname == cname or self._creates_cycle(cname, pname):
                raise ValueError(f"taxonomic cycle detected: {cname} is_a {pname}")
        else:
            pname = None

        rec = self._concepts.get(cname)
        if rec is None:
            rec = {
                "name": cname,
                "n": 0.0,
                "m2_scale": 1.0,
                "mean": [0.0] * self.latent_dim,
                "m2": [0.0] * self.latent_dim,
                "attributes": {},
                "parent": pname,
                "exemplars": [],
            }
            self._concepts[cname] = rec
        elif pname is not None:
            rec["parent"] = pname

        w = float(weight)
        prev_n = rec["n"]
        new_n = prev_n + w
        rec["n"] = new_n
        w_prev = prev_n / new_n
        w_cur = w / new_n
        m2_sc = rec.get("m2_scale", 1.0)
        half_old = [0.5 * xv[j] - 0.5 * rec["mean"][j] for j in range(self.latent_dim)]
        new_means = [w_prev * rec["mean"][j] + w_cur * xv[j] for j in range(self.latent_dim)]
        half_new = [0.5 * xv[j] - 0.5 * new_means[j] for j in range(self.latent_dim)]
        max_h = max([abs(v) for v in half_old] + [abs(v) for v in half_new] + [0.0])
        new_sc = max(m2_sc, max_h if (not math.isfinite(max_h) or max_h > 1e100 * m2_sc) else m2_sc)
        r_sq = (m2_sc / new_sc) ** 2 if new_sc != m2_sc else 1.0
        rec["m2_scale"] = new_sc
        rec["mean"] = new_means
        for j in range(self.latent_dim):
            rec["m2"][j] = rec["m2"][j] * r_sq + 4.0 * w * (half_old[j] / new_sc) * (half_new[j] / new_sc)

        if attributes and isinstance(attributes, dict):
            for ak, av in attributes.items():
                counts = rec["attributes"].setdefault(str(ak), {})
                sv = str(av)
                counts[sv] = counts.get(sv, 0.0) + w

        if len(rec["exemplars"]) < 16:
            rec["exemplars"].append(xv)
        else:
            # Replace exemplar closest to centroid using overflow-safe _mahal_sq
            mean_v = rec["mean"]
            unit_v = [1.0] * self.latent_dim
            closest_idx = min(range(len(rec["exemplars"])), key=lambda idx: self._mahal_sq(rec["exemplars"][idx], mean_v, unit_v))
            rec["exemplars"][closest_idx] = xv
        return self.get_concept(cname)

    def _concept_vars(self, rec):
        denom = max(1.0, rec["n"] - 1.0)
        m2_sc = rec.get("m2_scale", 1.0)
        out = []
        for m in rec["m2"]:
            var = max(self.min_variance, (m / denom) * m2_sc * m2_sc if m2_sc <= 1e140 else 1e300)
            out.append(min(1e300, var) if math.isfinite(var) else 1e300)
        return out

    @staticmethod
    def _mahal_sq(xv, center, vars_):
        tot = 0.0
        for j, var in enumerate(vars_):
            half_d = abs(0.5 * xv[j] - 0.5 * center[j])
            sv = math.sqrt(max(1e-300, var))
            z = (half_d / sv) * 2.0
            if not math.isfinite(z) or z > 1e140:
                return 1e300
            tot += z * z
            if not math.isfinite(tot):
                return 1e300
        return tot

    def get_concept(self, name):
        rec = self._concepts.get(str(name).strip())
        if rec is None:
            return None
        variances = self._concept_vars(rec)
        dominant_attrs = {
            k: max(vs.items(), key=lambda kv: (kv[1], kv[0]))[0]
            for k, vs in rec["attributes"].items() if vs
        }
        return {
            "name": rec["name"],
            "support": rec["n"],
            "mean": list(rec["mean"]),
            "variances": variances,
            "parent": rec["parent"],
            "dominant_attributes": dominant_attrs,
            "exemplar_count": len(rec["exemplars"]),
        }

    def ancestors(self, name):
        """Return taxonomic superclass lineage `[parent, grandparent, ...]`."""
        out = []
        cur = str(name).strip()
        seen = {cur}
        while cur in self._concepts and self._concepts[cur]["parent"] is not None:
            p = self._concepts[cur]["parent"]
            if p in seen:
                break
            out.append(p)
            seen.add(p)
            cur = p
        return out

    def classify(self, vec, attributes=None, top_k=3):
        """Rank concepts by precision-weighted Mahalanobis prototype + exemplar kernel + attribute match; flag OOD."""
        xv = _check_vec(vec, self.latent_dim, "vec")
        if not self._concepts:
            return {"matches": [], "ood": True, "best_distance2": None}
        attrs = dict(attributes or {})
        scored = []
        for cname, rec in self._concepts.items():
            vars_ = self._concept_vars(rec)
            dist2 = self._mahal_sq(xv, rec["mean"], vars_)
            ex_pool = rec["exemplars"] or [rec["mean"]]
            ex_d2 = min(self._mahal_sq(xv, ex, vars_) for ex in ex_pool)
            eff_d2 = min(1e300, 0.7 * dist2 + 0.3 * ex_d2)
            attr_score = 0.0
            if attrs and rec["attributes"]:
                hits = 0
                for ak, av in attrs.items():
                    dist_map = rec["attributes"].get(str(ak), {})
                    tot = sum(dist_map.values())
                    if tot > 0.0:
                        hits += dist_map.get(str(av), 0.0) / tot
                attr_score = hits / len(attrs)
            raw_log = -0.5 * (eff_d2 / max(1, self.latent_dim)) + 0.8 * attr_score
            scored.append((raw_log, eff_d2, cname))
        scored.sort(key=lambda t: (-t[0], t[1], t[2]))
        mx = scored[0][0]
        exps = [math.exp(max(-40.0, t[0] - mx)) for t in scored]
        z_sum = max(1e-12, sum(exps))
        matches = [
            {
                "concept": cname,
                "probability": round(exps[i] / z_sum, 6),
                "mahalanobis2": round(d2, 6),
                "ancestors": self.ancestors(cname),
            }
            for i, (_rl, d2, cname) in enumerate(scored[: int(top_k)])
        ]
        best_d2 = scored[0][1]
        return {"matches": matches, "ood": best_d2 > 3.5 * self.latent_dim, "best_distance2": best_d2}

    def export_state(self):
        return {
            "latent_dim": self.latent_dim,
            "min_variance": self.min_variance,
            "concepts": {
                k: {
                    "name": v["name"],
                    "n": v["n"],
                    "m2_scale": v.get("m2_scale", 1.0),
                    "mean": list(v["mean"]),
                    "m2": list(v["m2"]),
                    "attributes": {ak: dict(av) for ak, av in v["attributes"].items()},
                    "parent": v["parent"],
                    "exemplars": [list(ex) for ex in v["exemplars"]],
                }
                for k, v in self._concepts.items()
            },
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        if int(data.get("latent_dim", self.latent_dim)) != self.latent_dim:
            raise ValueError("ConceptSpace latent_dim mismatch")
        loaded = {}
        for k, v in (data.get("concepts") or {}).items():
            n_val = float(v["n"])
            m2_sc = float(v.get("m2_scale", 1.0))
            if not _is_num(n_val) or n_val < 0.0 or not _is_num(m2_sc) or m2_sc <= 0.0:
                raise ValueError("invalid concept support/scale")
            mean_v = _check_vec(v["mean"], self.latent_dim, "concept.mean")
            m2_v = _check_vec(v["m2"], self.latent_dim, "concept.m2")
            if any(m < 0.0 for m in m2_v):
                raise ValueError("concept m2 must be non-negative")
            raw_exs = v.get("exemplars")
            if not isinstance(raw_exs, list) or not raw_exs:
                raise ValueError("concept must carry non-empty exemplars list")
            exs = [_check_vec(ex, self.latent_dim, "concept.exemplar") for ex in raw_exs]
            loaded[str(k)] = {
                "name": str(v["name"]),
                "n": n_val,
                "m2_scale": m2_sc,
                "mean": mean_v,
                "m2": m2_v,
                "attributes": {str(ak): {str(sk): float(sv) for sk, sv in av.items()} for ak, av in (v.get("attributes") or {}).items()},
                "parent": v.get("parent"),
                "exemplars": exs,
            }
        self._concepts = loaded
