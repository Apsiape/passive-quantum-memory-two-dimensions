"""Independent test of the algebraic steps of the center argument (the
algebras A_i, the weighted projection Q onto D_0 = A_0 (x) B(R), Q(D_1) in Z(A_0) (x) B(R),
and the Pythagoras bound), on commuting Hamiltonians including examples where a region
algebra is nonabelian with a nontrivial center.  Run: python -I -B center_test.py
Material: 4 qubits on a line (0-1-2-3); reference: 1 qubit (index 4).  Regions R0={0,1}, R1={3}
(disjoint; the geometric r-thickening is not needed for the algebra).
"""
import itertools, json, math
import numpy as np

rng = np.random.default_rng(7)
I2 = np.eye(2); X = np.array([[0., 1.], [1., 0.]]); Y = np.array([[0, -1j], [1j, 0]]); Zp = np.diag([1., -1.])
PAULI = [I2, X, Y, Zp]
NM, NR = 4, 1
N = NM + NR
D = 2 ** N


def kron_all(ops):
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, o)
    return out


def rand_unitary(d):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(A)
    return Q * (np.diag(R) / abs(np.diag(R)))


def mat_fn(M, f):
    w, V = np.linalg.eigh(M)
    return (V * f(w)) @ V.conj().T


def pauli_string(labels):
    return kron_all([PAULI[l] for l in labels])


def make_model():
    """Random functions of commuting Pauli products on the material (non-Pauli after a random
    product-unitary conjugation).  Commuting generators: Z0Z1? No: we choose a random maximal-ish
    commuting set from a pool, then random subsets, so the region algebras vary."""
    pool = []
    for labels in itertools.product(range(4), repeat=NM):
        if sum(1 for l in labels if l) == 0:
            continue
        sup = [q for q in range(NM) if labels[q]]
        if max(sup) - min(sup) <= 1:  # range-1 terms
            pool.append(labels)
    rng.shuffle(pool)
    chosen = []
    def comm(a, b):
        anti = sum(1 for x, y in zip(a, b) if x and y and x != y)
        return anti % 2 == 0
    for p in pool:
        if all(comm(p, c) for c in chosen) and rng.random() < 0.5:
            chosen.append(p)
    # terms: random real functions of single chosen generators and of pairs sharing support
    U = kron_all([rand_unitary(2) for _ in range(NM)] + [I2])
    terms = []
    for p in chosen:
        P = pauli_string(list(p) + [0])
        a = rng.normal()
        terms.append(U @ (a * P) @ U.conj().T)
    for p, q in itertools.combinations(chosen, 2):
        sp = {i for i in range(NM) if p[i]}; sq = {i for i in range(NM) if q[i]}
        if len(sp | sq) <= 2 and max(sp | sq) - min(sp | sq) <= 1 and rng.random() < 0.5:
            P = pauli_string(list(p) + [0]) @ pauli_string(list(q) + [0])
            terms.append(U @ (rng.normal() * P) @ U.conj().T)
    return terms, chosen


def embed_region(op, region):
    """op acts on qubits in region (sorted); identity elsewhere (including the reference)."""
    k = len(region)
    rest = [q for q in range(N) if q not in region]
    full = np.kron(op, np.eye(2 ** (N - k)))
    perm = region + rest
    # full acts on ordering perm; reorder to 0..N-1
    T = full.reshape([2] * (2 * N))
    inv = np.argsort(perm)
    T = T.transpose(list(inv) + [N + i for i in inv])
    return T.reshape(D, D)


def commutant_on(region, terms):
    k = len(region)
    basis = []
    for labels in itertools.product(range(4), repeat=k):
        basis.append(embed_region(kron_all([PAULI[l] for l in labels]), region))
    cols = []
    for b in basis:
        cols.append(np.concatenate([(b @ h - h @ b).reshape(-1) for h in terms]))
    M = np.stack(cols, axis=1)
    _, s, Vh = np.linalg.svd(M, full_matrices=False)
    null = Vh[np.sum(s > 1e-9):].conj().T
    ops = [np.tensordot(null[:, j], np.stack(basis), axes=1) for j in range(null.shape[1])]
    return ops


def with_reference(ops):
    out = []
    for o in ops:
        for l in range(4):
            out.append(o @ embed_region(PAULI[l], [NM]))
    return out


def euclid(ops, Wh):
    return np.stack([(o @ Wh).reshape(-1) for o in ops], axis=1)


def orth(M, tol=1e-9):
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > tol * max(1.0, s[0])]


def make_structured():
    """A0 = B(q0) (x) {commutant of Z1}: non-abelian with 2-dim center; A1 = functions of Z3.
    Terms a Z1Z2 + b Z2Z3 + c Z2 + e Z1 + f X0? (no: q0 left free), rotated by a product unitary."""
    U = kron_all([rand_unitary(2) for _ in range(NM)] + [I2])
    a, b, c, e = rng.normal(size=4)
    raw = [a * pauli_string([0, 3, 3, 0, 0]), b * pauli_string([0, 0, 3, 3, 0]),
           c * pauli_string([0, 0, 3, 0, 0]), e * pauli_string([0, 3, 0, 0, 0])]
    return [U @ t @ U.conj().T for t in raw], None


def run_instance(beta, structured=False):
    terms, chosen = make_structured() if structured else make_model()
    for a, b in itertools.combinations(terms, 2):
        assert np.abs(a @ b - b @ a).max() < 1e-10
    H = sum(terms) if terms else np.zeros((D, D))
    gam = mat_fn(H, lambda w: np.exp(-beta * (w - w.min())))
    tau = gam / np.trace(gam).real
    th = mat_fn(tau, np.sqrt); thi = np.linalg.inv(th)
    A0 = commutant_on([0, 1], terms)
    A1 = commutant_on([3], terms)
    # structure of A0: dimension, abelian?, center dimension
    def is_abelian(ops):
        return all(np.abs(a @ b - b @ a).max() < 1e-9 for a, b in itertools.combinations(ops, 2))
    # center of A0 = elements of A0 commuting with all of A0
    cols = []
    for a in A0:
        cols.append(np.concatenate([(a @ b - b @ a).reshape(-1) for b in A0]))
    M = np.stack(cols, axis=1)
    _, s, Vh = np.linalg.svd(M, full_matrices=False)
    cnull = Vh[np.sum(s > 1e-9):].conj().T
    Z0 = [np.tensordot(cnull[:, j], np.stack(A0), axes=1) for j in range(cnull.shape[1])]
    # A_i commute with tau and with each other
    comm_tau = max(np.abs(a @ tau - tau @ a).max() for a in A0 + A1)
    comm_01 = max(np.abs(a @ b - b @ a).max() for a in A0 for b in A1)
    D0 = with_reference(A0); D1 = with_reference(A1); B = with_reference(Z0)
    Q0 = orth(euclid(D0, th)); Qcenter = orth(euclid(B, th)); Q1 = orth(euclid(D1, th))
    # Q(D_1) must lie in B: residual of Q0 Q0^dag z1 after projecting on B
    worst_out_of_center = 0.0
    QT = orth(euclid(with_reference([np.eye(D)]), th))  # I_material (x) B(R)
    nontriv = 0.0
    for z in D1:
        v = (z @ th).reshape(-1)
        qv = Q0 @ (Q0.conj().T @ v)
        res = qv - Qcenter @ (Qcenter.conj().T @ qv)
        worst_out_of_center = max(worst_out_of_center, np.linalg.norm(res) / max(1e-12, np.linalg.norm(v)))
        nontriv = max(nontriv, np.linalg.norm(qv - QT @ (QT.conj().T @ qv)) / max(1e-12, np.linalg.norm(v)))
    # Pythagoras on random Z
    worst_residual = -1e9
    for _ in range(20):
        Zr = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
        v = (Zr @ th).reshape(-1)
        d = lambda Q: np.linalg.norm(v - Q @ (Q.conj().T @ v)) ** 2
        worst_residual = max(worst_residual, d(Qcenter) - d(Q0) - d(Q1))
    return dict(beta=beta, n_terms=len(terms), dimA0=len(A0), dimA1=len(A1), dimZ0=len(Z0),
                A0_abelian=is_abelian(A0), comm_A_tau=float(comm_tau), comm_A0_A1=float(comm_01),
                worst_Q_D1_outside_center=float(worst_out_of_center),
                max_Q_D1_beyond_trivial_material=float(nontriv),
                worst_pythagoras_violation=float(worst_residual))


def main():
    rows = [run_instance(beta) for beta in (0.3, 1.0, 3.0) for _ in range(8)]
    rows += [run_instance(beta, structured=True) for beta in (0.3, 1.0, 3.0) for _ in range(4)]
    nonab = [r for r in rows if not r["A0_abelian"] and r["dimZ0"] > 1]
    summary = dict(instances=len(rows), nonabelian_with_nontrivial_center=len(nonab),
                   max_comm_A_tau=max(r["comm_A_tau"] for r in rows),
                   max_comm_A0_A1=max(r["comm_A0_A1"] for r in rows),
                   max_Q_D1_outside_center=max(r["worst_Q_D1_outside_center"] for r in rows),
                   max_pythagoras_violation=max(r["worst_pythagoras_violation"] for r in rows),
                   rows=rows)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
