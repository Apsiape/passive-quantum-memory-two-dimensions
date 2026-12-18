# Changes in 1.0.1

The two-dimensional lifetime bounds are unchanged. At fixed positive temperature and a fixed Bell fidelity margin above one half, the upper bound is independent of system size for an exact Gibbs-marginal write and at most linear in the number of sites for any preparation.

## Scope of the results

- The opening distinguishes the required local Davies noise from additional Gibbs-preserving dynamics. The rate floor multiplies the Metropolis factor and includes zero frequency.
- Theorem B displays the full channel bound with its parameter dependence. The measurement basis is fixed, and the comparison channel inserts the measurement at a uniformly random time.
- Theorem C states the existence threshold explicitly. In three dimensions one translation-invariant interaction works at a tuned temperature with a specified bath. Other Gibbs-preserving dynamics can destroy that protection.

## Proofs and prior work

- Lemma 3.1 specifies its Gibbs weight. The strip argument gives the product of the bounds for individual cuts and identifies the prior work on overlapping intervals.
- The register reduction treats exact divisibility separately. The narrow-sheet case and the role of the reference in the diamond norm bound are explicit.
- The discussion now cites [Pastawski, Kay, Schuch and Cirac](https://arxiv.org/abs/0904.4861). With a nonlocal protecting Hamiltonian and an initialized clock, independent depolarization already allows logarithmic storage time. The remaining question concerns a nonthermal write under the local Davies–Metropolis bath with only the material Hamiltonian generating coherent motion.
- The literature comparison gives the hypotheses of the Gibbs preparation results and distinguishes earlier three-dimensional memory constructions.

## Reproducing the examples

Appendix A gives the qubit input state and distinguishes the two numerical evolution methods. It specifies which part of the center estimate is tested. The programs now check the sharper qubit small-set coefficient, the angle and production ratios, and the strict sign in the sampled compression test. The quoted center residual describes the saved example. The seeds and example outputs are unchanged.
