"""Tests of the overlap angle, cut contraction and small-set constant.  Run: python -I -B angle_test.py

For each random commuting, non-Pauli Hamiltonian on a short chain of slices (with
untested sites inside slices) we compute by SVD the cosine of the Friedrichs angle
between K_{U_{I1}} (-) K and K_{U_{I2}} (-) K in the right-weighted inner product
<X,Y>_W = Tr X^dag Y W, i.e. sup |<X,Y>| / (|X||Y|), and compare it with
  paper bound   theta = (1-eta)^{ceil(h/r)/2}, eta = exp(-2 beta b_*),
  sharper bound prod over all admissible cuts k=u-1, u-1+r, ..., <= v of (1-eta_k)^{1/2}.
Everything is embedded in Euclidean coordinates X -> X W^{1/2}.
"""
import itertools, json, math, sys
import numpy as np

rng = np.random.default_rng(20261214)
I2 = np.eye(2); X = np.array([[0., 1.], [1., 0.]]); Zp = np.diag([1., -1.])


def kron_all(ops):
    out = np.array([[1.0]])
    for o in ops:
        out = np.kron(out, o)
    return out


def site_op(op, q, n):
    return kron_all([op if i == q else I2 for i in range(n)])


def herm_fn(M):
    w, V = np.linalg.eigh(M)
    return w, V


def mat_fn(M, f):
    w, V = np.linalg.eigh(M)
    return (V * f(w)) @ V.conj().T


def rand_orth(d):
    A = rng.normal(size=(d, d))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


def basis_KU(U, n):
    """Matrix units acting as identity on qubits in U (orthogonal basis of K_U, common HS norm 2**(len(U)/2))."""
    comp = [q for q in range(n) if q not in U]
    units = [np.array([[1., 0.], [0., 0.]]), np.array([[0., 1.], [0., 0.]]),
             np.array([[0., 0.], [1., 0.]]), np.array([[0., 0.], [0., 1.]])]
    out = []
    for choice in itertools.product(range(4), repeat=len(comp)):
        ops = []
        c = iter(choice)
        for q in range(n):
            ops.append(I2 if q in U else units[next(c)])
        out.append(kron_all(ops))
    return out


def euclid(ops, Wh):
    return np.stack([(o @ Wh).reshape(-1) for o in ops], axis=1)


def orth(M, tol=1e-9):
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > tol * max(1.0, s[0])]


# ---------------------------------------------------------------- models
def model_A(S):
    """S slices of two qubits (2j, 2j+1). Classical random energies on adjacent slice pairs,
    rotated by random intra-slice orthogonal 4x4 V_j.  Commuting, non-Pauli, possibly frustrated."""
    n = 2 * S
    V = kron_all([rand_orth(4) for _ in range(S)])
    terms = []  # (operator, slice support set)
    for j in range(S):
        d = np.zeros(2 ** n)
        loc = rng.normal(size=4)
        for k in range(2 ** n):
            bits = [(k >> (n - 1 - q)) & 1 for q in range(n)]
            d[k] = loc[2 * bits[2 * j] + bits[2 * j + 1]]
        terms.append((V @ np.diag(d) @ V.T, {j}))
    for j in range(S - 1):
        d = np.zeros(2 ** n)
        loc = rng.normal(size=16)
        for k in range(2 ** n):
            bits = [(k >> (n - 1 - q)) & 1 for q in range(n)]
            idx = 8 * bits[2 * j] + 4 * bits[2 * j + 1] + 2 * bits[2 * j + 2] + bits[2 * j + 3]
            d[k] = loc[idx]
        terms.append((V @ np.diag(d) @ V.T, {j, j + 1}))
    slice_of = {q: q // 2 for q in range(n)}
    return n, S, 1, terms, slice_of


def cluster_ops(n, nbrs):
    Ks = []
    for v in range(n):
        ops = [I2] * n
        ops[v] = X
        for u in nbrs[v]:
            ops[u] = Zp
        Ks.append(kron_all(ops))
    return Ks


def model_B(n):
    """Single-qubit slices.  1D cluster stabilizers K_i, terms a K_i + b K_{i+1} + c K_i K_{i+1},
    conjugated by random real single-qubit rotations: commuting, non-Pauli, entangled."""
    nbrs = {v: [u for u in (v - 1, v + 1) if 0 <= u < n] for v in range(n)}
    Ks = cluster_ops(n, nbrs)
    R = kron_all([rand_orth(2) for _ in range(n)])
    terms = []
    for i in range(n - 1):
        a, b, c = rng.normal(size=3)
        h = a * Ks[i] + b * Ks[i + 1] + c * Ks[i] @ Ks[i + 1]
        sup = set(range(max(0, i - 1), min(n, i + 3)))
        terms.append((R @ h @ R.T, sup))
    slice_of = {q: q for q in range(n)}
    return n, n, 3, terms, slice_of


def model_C(S):
    """Two-leg ladder, slices are rungs (qubits 2j top, 2j+1 bottom).  2D cluster stabilizers
    on the ladder graph, terms a K_v + c K_v K_partner, random rotations.  r = 2 rungs."""
    n = 2 * S
    nbrs = {}
    for v in range(n):
        j, leg = divmod(v, 2)
        nb = [2 * j + (1 - leg)]
        for jj in (j - 1, j + 1):
            if 0 <= jj < S:
                nb.append(2 * jj + leg)
        nbrs[v] = nb
    Ks = cluster_ops(n, nbrs)
    R = kron_all([rand_orth(2) for _ in range(n)])
    terms = []
    for v in range(n):
        j = v // 2
        a, c = rng.normal(size=2)
        partner = 2 * j + (1 - v % 2)
        h = a * Ks[v] + (c * Ks[v] @ Ks[partner] if v % 2 == 0 else 0)
        sup = set(range(max(0, j - 1), min(S, j + 2)))
        terms.append((R @ h @ R.T, sup))
    slice_of = {q: q // 2 for q in range(n)}
    return n, S, 2, terms, slice_of


# ---------------------------------------------------------------- tests
def check_commuting(terms):
    m = 0.0
    for (h1, _), (h2, _) in itertools.combinations(terms, 2):
        m = max(m, np.abs(h1 @ h2 - h2 @ h1).max())
    return m


def angle_case(n, S, r, terms, slice_of, tested, beta, u, v, record):
    # normalise so that every term has norm <= 1 (J = 1)
    terms = [(h / max(1.0, np.linalg.norm(h, 2)), s) for h, s in terms]
    H = sum(h for h, _ in terms)
    W = mat_fn(H, lambda w: np.exp(-beta * (w - w.min())))
    Wh = mat_fn(H, lambda w: np.exp(-beta * (w - w.min()) / 2))
    p, q = 0, S - 1
    U_I = [x for x in range(n) if tested[x]]
    U_1 = [x for x in U_I if p <= slice_of[x] <= v]
    U_2 = [x for x in U_I if u <= slice_of[x] <= q]
    Q1, _ = np.linalg.qr(euclid(basis_KU(U_1, n), Wh))
    Q2, _ = np.linalg.qr(euclid(basis_KU(U_2, n), Wh))
    dimK = 4 ** (n - len(U_I))
    if Q1.shape[1] <= dimK or Q2.shape[1] <= dimK:
        return None
    Ua, sv, Vt = np.linalg.svd(Q1.T @ Q2)
    assert sv[dimK - 1] > 1 - 1e-8, sv[dimK - 1]   # K = K1 cap K2 gives exactly dimK unit values
    cosF = float(sv[dimK])
    xv = Q1 @ Ua[:, dimK]; yv = Q2 @ Vt[dimK, :]
    # cut costs
    def cut_norm(k):
        G = [h for h, s in terms if min(s) <= k < max(s)]
        if not G:
            return 0.0
        return float(np.linalg.norm(sum(G), 2))
    bstar = max(cut_norm(k) for k in range(S - 1))
    eta = math.exp(-2 * beta * bstar)
    hh = v - u + 1
    paper = (1 - eta) ** (math.ceil(hh / r) / 2)
    cuts = list(range(u - 1, v + 1, r))
    sharp = 1.0
    for k in cuts:
        sharp *= (1 - math.exp(-2 * beta * cut_norm(k))) ** 0.5
    record.append(dict(cosF=cosF, paper_bound=paper, sharp_bound=sharp, beta=beta, u=u, v=v,
                       ratio_paper=cosF / paper if paper > 0 else float('inf'),
                       ratio_sharp=cosF / sharp if sharp > 0 else float('inf')))
    return cosF, paper, sharp, (xv, yv, W, Wh, U_I, terms, cuts)


def explicit_iteration(n, S, data, slice_of, beta):
    """Run the cut map on the extremal pair and test centering, cross terms and contraction."""
    xv, yv, W, Wh, U_I, terms, cuts = data
    Whinv = np.linalg.inv(Wh)
    Xop = xv.reshape(2 ** n, 2 ** n) @ Whinv
    Yop = yv.reshape(2 ** n, 2 ** n) @ Whinv
    ip = lambda A, B, Wt: np.trace(A.conj().T @ B @ Wt)
    cross0 = ip(Xop, Yop, W)
    Kops = basis_KU(U_I, n)
    Kstack = np.stack(Kops)
    VW = euclid(Kops, Wh)
    out = []
    for k in cuts:
        Gs = [h for h, sset in terms if min(sset) <= k < max(sset)]
        G = sum(Gs) if Gs else np.zeros_like(W)
        b = np.linalg.norm(G, 2) if Gs else 0.0
        F = mat_fn(G, lambda w: np.exp(beta * (w - b)))
        W0 = F @ W
        W0 = (W0 + W0.T) / 2
        W0h = mat_fn(W0, np.sqrt)
        # projection of Y onto K in the cut weight W0 (least squares in Euclidean coordinates)
        V0 = euclid(Kops, W0h)
        coef, *_ = np.linalg.lstsq(V0, (Yop @ W0h).reshape(-1), rcond=None)
        PY = np.tensordot(coef, Kstack, axes=1)
        D = Yop - PY
        Ynew = Yop - D @ F
        orthK = float(np.abs(VW.T @ (Ynew @ Wh).reshape(-1)).max())
        DX = abs(ip(Xop, D, W0))
        nY = ip(Yop, Yop, W).real; nYn = ip(Ynew, Ynew, W).real
        nD0 = ip(D, D, W0).real
        eta = math.exp(-2 * beta * b)
        out.append(dict(cut=k, cross_change=float(abs(ip(Xop, Ynew, W) - cross0)),
                        DX_W0=float(DX), Ynew_orth_K=float(orthK),
                        shrink=float(nYn / nY), bound=float(1 - eta),
                        shrink_slack=float(nY - nD0 - nYn), D0_over_Y=float(nD0 / nY)))
        Yop = Ynew
    return out


def small_set_constants(n, terms, beta, U, record):
    """Numerical optimum A with d_W(U,Z)^2 <= A sum_{x in U} c_x(Z) vs exp(2 beta b)/(2d), d=2."""
    terms = [(h / max(1.0, np.linalg.norm(h, 2)), s) for h, s in terms]
    H = sum(h for h, _ in terms)
    W = mat_fn(H, lambda w: np.exp(-beta * (w - w.min())))
    Wh = mat_fn(W, np.sqrt); Whi = np.linalg.inv(Wh)
    D = 2 ** n
    paulis = [I2 / math.sqrt(2), X / math.sqrt(2), np.array([[0, -1j], [1j, 0]]) / math.sqrt(2),
              Zp / math.sqrt(2)]
    L = np.zeros((D * D, D * D), dtype=complex)
    for x in U:
        for P in paulis[1:]:
            B = site_op(P, x, n)
            Bt = Whi @ B @ Wh
            # z -> B z - z Bt  (row-major vec: vec(A z C) = (A kron C^T) vec z)
            C = np.kron(B, np.eye(D)) - np.kron(np.eye(D), Bt.T)
            L += C.conj().T @ C
    w = np.linalg.eigvalsh((L + L.conj().T) / 2)
    dimK = 4 ** (n - len(U))
    lam = w[dimK]  # first nonzero eigenvalue (kernel = K_U)
    zero_ok = float(abs(w[:dimK]).max())
    assert lam > 0
    best = 1.0 / lam
    # For model_B, site labels are slice labels. Use the norm of the incident sum.
    G = [h for h, s in terms if set(s) & set(U)]
    b = float(np.linalg.norm(sum(G), 2)) if G else 0.0
    claimed = math.exp(2 * beta * b)
    record.append(dict(beta=beta, U=U, best=float(best), claimed_exp_2beta_b=claimed,
                       kernel_residual=zero_ok, ok=bool(best <= claimed * (1 + 1e-9) / 4)))


def main():
    rec_angle = []; rec_iter = []; rec7 = []
    worst = 0.0
    betas = [0.05, 0.3, 0.7, 1.0, 1.6]
    for trial in range(6):
        print('trial', trial, file=sys.stderr, flush=True)
        for maker in ("A", "B", "C"):
            if maker == "A":
                n, S, r, terms, sl = model_A(3)
            elif maker == "B":
                n, S, r, terms, sl = model_B(6)
            else:
                n, S, r, terms, sl = model_C(3)
            assert check_commuting(terms) < 1e-10
            # random tested mask with at least one tested and one untested site
            while True:
                tested = {x: bool(rng.random() < 0.6) for x in range(n)}
                if any(tested.values()) and not all(tested.values()):
                    break
            for beta in betas:
                # overlaps [u, v] with 1 <= u <= v <= S-2 so both I1, I2 are proper
                pairs = [(u, v) for u in range(1, S - 1) for v in range(u, S - 1)]
                if len(pairs) > 3:
                    pairs = [pairs[i] for i in rng.choice(len(pairs), 3, replace=False)]
                for u, v in pairs:
                    if True:
                        res = angle_case(n, S, r, terms, sl, tested, beta, u, v, rec_angle)
                        if res is None:
                            continue
                        cosF, paper, sharp, data = res
                        rec_angle[-1]["model"] = maker
                        if trial < 3 and beta in (0.3, 1.0):
                            it = explicit_iteration(n, S, data, sl, beta)
                            rec_iter.append(dict(model=maker, beta=beta, u=u, v=v, steps=it))
    for trial in range(3):
        n4, S4, r4, terms4, sl4 = model_B(4)
        for beta in (0.3, 1.0, 2.5):
            for U in ([0], [1, 2], [0, 3]):
                small_set_constants(n4, terms4, beta, U, rec7)
    viol_paper = [r for r in rec_angle if r["ratio_paper"] > 1 + 1e-9]
    viol_sharp = [r for r in rec_angle if r["ratio_sharp"] > 1 + 1e-9]
    iter_fail = []
    for blk in rec_iter:
        for s in blk["steps"]:
            if (s["cross_change"] > 1e-8 or s["DX_W0"] > 1e-8 or s["Ynew_orth_K"] > 1e-8
                    or s["shrink"] > s["bound"] + 1e-9 or s["shrink_slack"] < -1e-9):
                iter_fail.append((blk["model"], blk["beta"], s))
    summary = dict(
        n_angle_cases=len(rec_angle),
        max_cosF=max(r["cosF"] for r in rec_angle),
        max_ratio_cosF_over_paper_bound=max(r["ratio_paper"] for r in rec_angle),
        max_ratio_cosF_over_sharp_bound=max(r["ratio_sharp"] for r in rec_angle),
        violations_paper=len(viol_paper), violations_sharp=len(viol_sharp),
        n_iteration_steps=sum(len(b["steps"]) for b in rec_iter),
        iteration_invariant_failures=len(iter_fail),
        min_D0_over_Y=min(s["D0_over_Y"] for b in rec_iter for s in b["steps"]),
        small_set_constants=rec7,
        sample_tight_cases=sorted(rec_angle, key=lambda r: -r["ratio_sharp"])[:5],
    )
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
