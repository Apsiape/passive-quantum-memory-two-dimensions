"""Independent test of the register compression inequality:
F_K <= F_k + 2/k whenever K >= k^2, for the block encoder/decoder in the paper.
Random and adversarially hill-climbed channels Lambda on C^K (Lambda = write, evolve, read).
Also checks enc(I_k/k) = I_K/K.  Run: python -I -B compression_test.py
"""
import json, math
import numpy as np

rng = np.random.default_rng(5)


def bell(d):
    v = np.zeros(d * d, dtype=complex)
    for i in range(d):
        v[i * d + i] = 1
    return v / math.sqrt(d)


def apply_kraus_A(kraus, rho, dA_in, dR):
    # rho on A_in (x) R ; kraus maps A_in -> A_out
    out = 0
    for Kr in kraus:
        M = np.kron(Kr, np.eye(dR))
        out = out + M @ rho @ M.conj().T
    return out


def random_kraus(d_in, d_out, n):
    G = rng.normal(size=(n * d_out, d_in)) + 1j * rng.normal(size=(n * d_out, d_in))
    Q, _ = np.linalg.qr(G)  # isometry d_in -> n*d_out
    return [Q[i * d_out:(i + 1) * d_out, :] for i in range(n)]


def near_identity_kraus(d, eps):
    Ks = random_kraus(d, d, 3)
    U = np.eye(d)
    # mix identity with noise: sqrt(1-eps) I and sqrt(eps) * random channel
    return [math.sqrt(1 - eps) * U] + [math.sqrt(eps) * K for K in Ks]


def encoder_kraus(k, K):
    m = K // k; b = K - k * m; p = k * m / K
    # input C^k -> output C^K. Branch 1: psi -> psi (x) I_m/m on the first block, prob p.
    # Kraus: sqrt(p/m) * (I_k (x) |j>) embedded, j = 1..m.
    kraus = []
    for j in range(m):
        E = np.zeros((K, k), dtype=complex)
        for i in range(k):
            E[i * m + j, i] = 1
        kraus.append(math.sqrt(p / m) * E)
    # Branch 2: maximally mixed on the remaining b-dimensional block, prob 1-p: Kraus
    # sqrt((1-p)/b) |c><i| for c in the second block, i in C^k  (summing over i traces the input)
    for c in range(b):
        for i in range(k):
            E = np.zeros((K, k), dtype=complex)
            E[k * m + c, i] = 1
            kraus.append(math.sqrt((1 - p) / b) * E)
    return kraus


def decoder_kraus(k, K):
    m = K // k; b = K - k * m
    kraus = []
    # first block: trace out the m factor
    for j in range(m):
        E = np.zeros((k, K), dtype=complex)
        for i in range(k):
            E[i, i * m + j] = 1
        kraus.append(E)
    # second block -> fixed state |0>
    for c in range(b):
        E = np.zeros((k, K), dtype=complex)
        E[0, k * m + c] = 1
        kraus.append(E)
    return kraus


def compose(K2, K1):
    return [A @ B for A in K2 for B in K1]


def fidelity(kraus, d):
    phi = bell(d)
    rho = np.outer(phi, phi.conj())
    out = apply_kraus_A(kraus, rho, d, d)
    return (phi.conj() @ out @ phi).real


def check_trace_preserving(kraus, d_in):
    S = sum(Kr.conj().T @ Kr for Kr in kraus)
    return float(np.abs(S - np.eye(d_in)).max())


def gap(lam, k, K):
    enc = encoder_kraus(k, K); dec = decoder_kraus(k, K)
    FK = fidelity(lam, K)
    Fk = fidelity(compose(dec, compose(lam, enc)), k)
    return FK - Fk - 2.0 / k, FK, Fk


def main():
    rows = []
    worst = -1e9
    for k in (2, 3):
        for K in range(k * k, k * k + 7):
            enc = encoder_kraus(k, K); dec = decoder_kraus(k, K)
            tp = max(check_trace_preserving(enc, k), check_trace_preserving(dec, K))
            mixed = sum(E @ (np.eye(k) / k) @ E.conj().T for E in enc)
            enc_unital = float(np.abs(mixed - np.eye(K) / K).max())
            best = -1e9
            cand = [near_identity_kraus(K, e) for e in (0.0, 0.05, 0.3)]
            cand += [random_kraus(K, K, n) for n in (1, 2, 4) for _ in range(5)]
            # unitary channels (perfect memories up to a decoder mismatch)
            for _ in range(5):
                G = rng.normal(size=(K, K)) + 1j * rng.normal(size=(K, K))
                Q, _ = np.linalg.qr(G)
                cand.append([Q])
            for lam in cand:
                g, FK, Fk = gap(lam, k, K)
                best = max(best, g)
            # hill-climb on the Stinespring isometry to maximise F_K - F_k
            n = 3
            V = np.linalg.qr(rng.normal(size=(n * K, K)) + 1j * rng.normal(size=(n * K, K)))[0]
            cur = gap([V[i * K:(i + 1) * K] for i in range(n)], k, K)[0]
            step = 0.3
            for it in range(400):
                Vn = V + step * (rng.normal(size=V.shape) + 1j * rng.normal(size=V.shape))
                Vn = np.linalg.qr(Vn)[0]
                g = gap([Vn[i * K:(i + 1) * K] for i in range(n)], k, K)[0]
                if g > cur:
                    V, cur = Vn, g
                else:
                    step *= 0.995
            best = max(best, cur)
            worst = max(worst, best)
            rows.append(dict(k=k, K=K, tp_err=tp, enc_maps_mixed_to_mixed_err=enc_unital,
                             max_FK_minus_Fk_minus_2_over_k=best))
    print(json.dumps(dict(rows=rows, worst=float(worst), claim_holds=bool(worst <= 1e-9)), indent=1, default=float))


if __name__ == "__main__":
    main()
