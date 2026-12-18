"""Run the nine finite examples from any working directory. Use python -I -B verify.py."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def compare(x, y, label, tol=1e-9):
    if isinstance(y, dict):
        require(isinstance(x, dict) and x.keys() == y.keys(), label)
        for k in y:
            compare(x[k], y[k], f"{label}.{k}", tol)
    elif isinstance(y, list):
        require(isinstance(x, list) and len(x) == len(y), label)
        for i, val in enumerate(y):
            compare(x[i], val, f"{label}[{i}]", tol)
    elif isinstance(y, float):
        require(math.isclose(x, y, abs_tol=tol, rel_tol=tol), label)
    else:
        require(x == y, label)


def run(name):
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(HERE / (name + ".py"))],
        cwd=HERE, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    data = json.loads(result.stdout)
    example = json.loads((HERE / "expected" / (name + ".json")).read_bytes())
    if name in ("exact", "dense", "physical", "spectral"):
        compare(data, example, name)
    elif name == "angle_test":
        for key in ("n_angle_cases", "n_iteration_steps", "violations_paper",
                    "violations_sharp", "iteration_invariant_failures"):
            compare(data[key], example[key], key)
        require(data["n_angle_cases"] == 107 and data["n_iteration_steps"] == 26, name)
        require(data["violations_paper"] == data["violations_sharp"] ==
                data["iteration_invariant_failures"] == 0, name)
        for key in ("max_ratio_cosF_over_paper_bound", "max_ratio_cosF_over_sharp_bound"):
            compare(data[key], example[key], key, 1e-7)
        require(data["max_ratio_cosF_over_paper_bound"] < .952, name)
        checks = data["small_set_constants"]
        require(len(checks) == 27 and all(
            c["ok"] and c["kernel_residual"] < 1e-6
            and 0 < 4*c["best"] <= c["claimed_exp_2beta_b"]*(1 + 1e-9)
            for c in checks), name)
    elif name == "angle_ratios":
        compare(data, example, name, 1e-7)
        require(len(data["rows"]) == 15 and 0 < data["max_ratio"] < .373, name)
    elif name == "center_test":
        require(len(data["rows"]) == data["instances"] == 36 and
                data["nonabelian_with_nontrivial_center"] == 13, name)
        for key in ("max_comm_A_tau", "max_comm_A0_A1", "max_Q_D1_outside_center",
                    "max_pythagoras_violation"):
            require(data[key] < 1e-8, key)
        require(max(row["max_Q_D1_beyond_trivial_material"] for row in data["rows"]) > .1, name)
    elif name == "entropy_test":
        require(data["all_ok"] and len(data["cases"]) == 15, name)
        require(data["max_gibbs_residual"] < 1e-8, name)
        require(min(row["min_ratio_P_over_rhs"] for row in data["cases"]) > 1.19, name)
    elif name == "compression_test":
        require(len(data["rows"]) == 14 and data["claim_holds"] and data["worst"] < 0, name)
        require({(r["k"], r["K"]) for r in data["rows"]} ==
                {(k, k*k+i) for k in (2, 3) for i in range(7)}, name)
        for r in data["rows"]:
            require(r["tp_err"] < 1e-9 and r["enc_maps_mixed_to_mixed_err"] < 1e-9
                    and r["max_FK_minus_Fk_minus_2_over_k"] < 0, name)
    else:
        raise ValueError(name)
    print(name, "passed", flush=True)
    return data


def main():
    exact = run("exact")
    dense = run("dense")
    compare(exact["numeric"], dense["numeric"], "strip")
    compare(run("physical"), run("spectral"), "paired calculations", 1e-11)
    for name in ("entropy_test", "center_test", "angle_ratios", "angle_test", "compression_test"):
        run(name)
    print("9 programs passed")


if __name__ == "__main__":
    main()
