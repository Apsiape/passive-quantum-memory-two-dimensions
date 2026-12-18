"""Independent test of the entropy-production inequality and of Gibbs
invariance of the complete Metropolis Davies part.  Run: python -I -B entropy_test.py
Material: 3 qubits on a line with a random commuting non-Pauli Hamiltonian; reference: 1 qubit.
Checks, for random full-rank joint states rho:
  P := -Tr L(rho)(log rho - log tau)  >=  2 kappa sum_{x,nu,omega} b(omega) |[B_{x nu, omega}, Z]|_tau^2,
  C_tau(Z) <= n_* / (2 kappa min_omega b(omega)) P <= n_* e^{2 beta zJ} / (2 kappa) P,
with Z = sqrt(rho) tau^{-1/2}.
"""
import itertools, json, math
import numpy as np

rng = np.random.default_rng(99)
I2 = np.eye(2); X = np.array([[0., 1.], [1., 0.]]); Yp = np.array([[0, -1j], [1j, 0]]); Zp = np.diag([1., -1.])
NM = 3
DM = 2 ** NM; DR = 2; DT = DM * DR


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


def model():
    # cluster-type commuting generators on a 3-qubit line, random functions, random local rotations
    K0 = kron_all([X, Zp, I2]); K1 = kron_all([Zp, X, Zp]); K2 = kron_all([I2, Zp, X])
    U = kron_all([rand_unitary(2) for _ in range(NM)])
    a = rng.normal(size=5)
    terms = [a[0] * K0 + a[1] * K0 @ K1, a[2] * K1 + a[3] * K1 @ K2, a[4] * K2]
    supports = [{0, 1, 2}, {0, 1, 2}, {1, 2}]
    terms = [U @ t @ U.conj().T for t in terms]
    terms = [t / max(1.0, np.linalg.norm(t, 2)) for t in terms]
    return terms, supports


def run(beta, kappa=0.7):
    terms, sup = model()
    H = sum(terms)
    w, V = np.linalg.eigh(H)
    gam = mat_fn(H, lambda e: np.exp(-beta * (e - e.min())))
    gam /= np.trace(gam).real
    tau = np.kron(gam, np.eye(DR) / DR)
    # energy projections (group degenerate eigenvalues)
    levels = []
    for e in w:
        if not levels or abs(e - levels[-1]) > 1e-9:
            levels.append(e)
    Pi = {E: V[:, np.abs(w - E) < 1e-9] @ V[:, np.abs(w - E) < 1e-9].conj().T for E in levels}
    jumps = []  # (x, nu, omega, B_omega (x) I_R)
    nstar = 0
    max_absw = 0.0
    for x in range(NM):
        for nu, P in enumerate([X, Yp, Zp]):
            B = kron_all([P / math.sqrt(2) if q == x else I2 for q in range(NM)])
            comps = {}
            for E in levels:
                for E2 in levels:
                    om = E2 - E
                    blk = Pi[E] @ B @ Pi[E2]
                    if np.abs(blk).max() > 1e-12:
                        key = round(om, 9)
                        comps[key] = comps.get(key, 0) + blk
            nstar = max(nstar, len(comps))
            for om, Bw in comps.items():
                max_absw = max(max_absw, abs(om))
                jumps.append((x, nu, om, np.kron(Bw, np.eye(DR)), np.kron(B, np.eye(DR))))
    b = lambda om: min(1.0, math.exp(beta * om))

    def L(rho):
        out = np.zeros_like(rho)
        for x, nu, om, J, _ in jumps:
            JdJ = J.conj().T @ J
            out += kappa * b(om) * (J @ rho @ J.conj().T - 0.5 * (JdJ @ rho + rho @ JdJ))
        return out

    gibbs_residual = float(np.abs(L(tau)).max())
    logtau = mat_fn(tau, np.log)
    th = mat_fn(tau, np.sqrt); thi = np.linalg.inv(th)
    rows = []
    for _ in range(15):
        G = rng.normal(size=(DT, DT)) + 1j * rng.normal(size=(DT, DT))
        rho = G @ G.conj().T
        # Mix with the leading eigenprojector to include nearly pure inputs.
        mix = rng.choice([1e-3, 0.05, 1.0])
        rho = rho / np.trace(rho).real
        top = np.linalg.eigh(rho)[1][:, -1]
        rho = (1 - mix) * np.outer(top, top.conj()) + mix * rho
        rho = (rho + rho.conj().T) / 2
        rho /= np.trace(rho).real
        P = -np.trace(L(rho) @ (mat_fn(rho, np.log) - logtau)).real
        Xs = mat_fn(rho, np.sqrt)
        Z = Xs @ thi
        nrm = lambda A: np.trace(A.conj().T @ A @ tau).real
        rhs = 2 * kappa * sum(b(om) * nrm(J @ Z - Z @ J) for x, nu, om, J, _ in jumps)
        C = 0.0
        seen = set()
        for x, nu, om, J, B in jumps:
            if (x, nu) in seen:
                continue
            seen.add((x, nu))
            C += nrm(B @ Z - Z @ B)
        minb = min(b(om) for _, _, om, _, _ in jumps)
        rows.append(dict(P=P, rhs=rhs, ok_production=bool(P >= rhs * (1 - 1e-9) - 1e-12),
                         C=C, C_bound_minb=nstar / (2 * kappa * minb) * P,
                         ok_C=bool(C <= nstar / (2 * kappa * minb) * P * (1 + 1e-9) + 1e-12)))
    assert len(rows) == 15
    return dict(beta=beta, nstar=nstar, gibbs_residual=gibbs_residual, max_abs_omega=max_absw,
                min_ratio_P_over_rhs=min(r["P"] / r["rhs"] for r in rows if r["rhs"] > 0),
                all_ok_production=all(r["ok_production"] for r in rows), all_okC=all(r["ok_C"] for r in rows))


def main():
    out = [run(beta) for beta in (0.0, 0.4, 1.0, 2.5, 6.0) for _ in range(3)]
    print(json.dumps(dict(cases=out, all_ok=all(c["all_ok_production"] and c["all_okC"] for c in out),
                          max_gibbs_residual=max(c["gibbs_residual"] for c in out)), indent=1))


if __name__ == "__main__":
    main()
