# -*- coding: utf-8 -*-
"""
ET4244 Final Project - Global Solver SCIP Only (Fixed Model)
Paper: Dynamic Energy-Efficient Power Allocation in Multibeam Satellite Systems

Fokus output Requirement 3b/3e:
1) Big-O complexity
2) computation time
3) number of iterations / branch-and-bound nodes
4) optimal solution dalam bentuk matriks P*[beam, subcarrier]
5) optimal objective f(P*) = USC(P*) + w P_tot(P*)

Perbaikan dibanding model awal:
- Semua kapasitas diskalakan ke Mbps, bukan bps, agar numerik lebih stabil.
- Channel gain dinormalisasi terhadap noise: H = G / sigma^2.
- SINR ditulis sebagai log(num) - log(den), bukan log(1 + rasio langsung).
- Ditambahkan auxiliary variable den[i,k] dan num[i,k] dengan bounds positif.
- Diberikan initial feasible solution agar SCIP tidak berhenti pada solusi trivial p=0.
- Tidak memakai pandas dan tidak memakai Couenne.

Catatan:
- SCIP adalah global solver. Pyomo hanya framework pemodelan.
- Jika N=7,K=4 terlalu lama, ubah N dan K di bagian CONFIG menjadi lebih kecil.
"""

import os
import re
import csv
import time
import math
import warnings
from typing import Dict, Any, Tuple

import numpy as np

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================

# Path SCIP milik kamu
SCIP_PATH = r"C:\Users\Muthia\Documents\OPTIM\scipoptsuite-10.0.2-win-x64\scipoptsuite-10.0.2-win-x64\bin\scip.exe"

# Ukuran model.
# Untuk hasil matriks seperti paper: N=7, K=4.
# Kalau komputasi terlalu lama, coba N=2,K=2 atau N=3,K=2.
N = 2
K = 2

# Parameter paper Table I
BSC_MHZ = 125.0       # BSC = 125 MHz, kapasitas output dalam Mbps
SIGMA2_DBW = -124     # thermal noise power dBW
SIGMA2 = 10 ** (SIGMA2_DBW / 10)
PMAX_BEAM = 100.0     # W
PMAX_TOT = 500.0      # W

# Bobot w = 10 Mbps/W.
# Karena objective kita pakai Mbps, maka w cukup 10, bukan 10e6.
W_WEIGHT = 10.0

# Traffic demand: C_req_i = r*i, r=0.7 Gbps = 700 Mbps
TRAFFIC_SLOPE_MBPS = 700.0
C_REQ_MBPS = np.array([TRAFFIC_SLOPE_MBPS * (i + 1) for i in range(N)])

# Time limit dan optimality gap SCIP
TIME_LIMIT_SEC = 300
REL_GAP = 1e-4

# Lower bound kecil untuk stabilitas numerik log/derivative.
# Nilai ini sangat kecil, sehingga tidak mengubah substansi model.
P_MIN = 1e-7

# Seed agar channel reproducible
RANDOM_SEED = 42

# =============================================================================
# CHANNEL MODEL
# =============================================================================

def build_channel_gain() -> np.ndarray:
    """
    Membuat G[k,j,i] = channel power gain beam-j -> user-i pada SC-k.
    Mengikuti struktur parameter paper, tetapi posisi user/rain dibuat synthetic
    reproducible agar code mandiri.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    G = np.zeros((K, N, N), dtype=float)

    for k in range(K):
        for j in range(N):
            for i in range(N):
                rain = rng.normal(2.6, 1.63)
                if j == i:
                    # Direct link: FSPL - satellite antenna gain - user antenna gain + rain
                    loss_db = 210.0 - 52.0 - 41.7 + rain
                else:
                    # Interference link dibuat lebih lemah sekitar 20 dB
                    loss_db = 210.0 - 52.0 + 20.0 - 41.7 + rain
                G[k, j, i] = 10 ** (-loss_db / 10.0)
    return G

G_CHANNEL = build_channel_gain()

# Normalized channel agar numerik SCIP lebih stabil:
# SINR = (Gii*p) / (sum Gji*p + sigma2)
#      = (Hii*p) / (sum Hji*p + 1), dengan H = G/sigma2
H_CHANNEL = G_CHANNEL / SIGMA2

# =============================================================================
# NUMERIC EVALUATION FUNCTIONS
# =============================================================================

def sinr_numeric(p: np.ndarray, i: int, k: int) -> float:
    signal = H_CHANNEL[k, i, i] * p[i, k]
    interference = sum(H_CHANNEL[k, j, i] * p[j, k] for j in range(N) if j != i)
    return signal / (1.0 + interference)


def capacity_numeric_mbps(p: np.ndarray, i: int) -> float:
    return float(sum(BSC_MHZ * math.log2(1.0 + sinr_numeric(p, i, k)) for k in range(K)))


def usc_numeric_mbps(p: np.ndarray) -> float:
    return float(sum(max(C_REQ_MBPS[i] - capacity_numeric_mbps(p, i), 0.0) for i in range(N)))


def ptot_numeric(p: np.ndarray) -> float:
    return float(np.sum(p))


def objective_numeric_mbps(p: np.ndarray, w: float = W_WEIGHT) -> float:
    return usc_numeric_mbps(p) + w * ptot_numeric(p)


def feasible_uniform_power() -> np.ndarray:
    """Initial feasible power matrix."""
    p0 = min(PMAX_BEAM / K, PMAX_TOT / (N * K))
    return 0.7 * p0 * np.ones((N, K), dtype=float)

# =============================================================================
# SCIP MODEL VIA PYOMO
# =============================================================================

def solve_with_scip() -> Dict[str, Any]:
    try:
        import pyomo.environ as pyo
    except ImportError as e:
        raise RuntimeError(
            "Pyomo belum terinstall. Jalankan: .\\.venv\\Scripts\\python.exe -m pip install pyomo"
        ) from e

    if not os.path.exists(SCIP_PATH):
        raise FileNotFoundError(
            f"SCIP_PATH tidak ditemukan:\n{SCIP_PATH}\n"
            "Periksa lagi lokasi scip.exe di laptop kamu."
        )

    print("\n" + "=" * 78)
    print("GLOBAL SOLVER: SCIP")
    print("=" * 78)
    print(f"Model size          : N={N} beams, K={K} subcarriers")
    print(f"Decision variables  : p[i,k] = {N*K} transmit-power variables")
    print(f"Capacity scale      : Mbps")
    print(f"Weight w            : {W_WEIGHT:.2f} Mbps/W")
    print(f"SCIP executable     : {SCIP_PATH}")

    # Sanity check: solusi p=0 vs initial feasible
    p_zero = np.zeros((N, K), dtype=float)
    p_init = feasible_uniform_power()
    print("\nSanity check objective:")
    print(f"  p = 0 objective        : {objective_numeric_mbps(p_zero):,.4f} Mbps")
    print(f"  initial feasible obj   : {objective_numeric_mbps(p_init):,.4f} Mbps")
    if objective_numeric_mbps(p_init) < objective_numeric_mbps(p_zero):
        print("  OK: ada solusi feasible yang lebih baik daripada p=0.")
    else:
        print("  WARNING: initial feasible belum lebih baik dari p=0. Cek channel/demand/w.")

    ln2 = math.log(2.0)
    m = pyo.ConcreteModel(name="ET4244_SCIP_Global_Power_Allocation")
    m.I = pyo.RangeSet(0, N - 1)
    m.K = pyo.RangeSet(0, K - 1)

    # Initial values
    p0 = feasible_uniform_power()

    # Variabel daya p[i,k]
    m.p = pyo.Var(
        m.I, m.K,
        domain=pyo.NonNegativeReals,
        bounds=(P_MIN, PMAX_BEAM),
        initialize=lambda mod, i, k: float(p0[i, k])
    )

    # Variabel t[i] untuk USC epigraph
    def init_t(mod, i):
        return max(float(C_REQ_MBPS[i] - capacity_numeric_mbps(p0, i)), 0.0)

    m.t = pyo.Var(
        m.I,
        domain=pyo.NonNegativeReals,
        bounds=(0.0, float(max(C_REQ_MBPS) * 2.0)),
        initialize=init_t
    )

    # Auxiliary den dan num untuk memperbaiki stabilitas nonlinear log
    # den[i,k] = 1 + sum_{j!=i} H[k,j,i] p[j,k]
    # num[i,k] = den[i,k] + H[k,i,i] p[i,k]
    def den_bounds(mod, i, k):
        ub = 1.0 + sum(H_CHANNEL[k, j, i] * PMAX_BEAM for j in range(N) if j != i)
        return (1.0, max(1.0 + 1e-9, float(ub)))

    def num_bounds(mod, i, k):
        den_ub = 1.0 + sum(H_CHANNEL[k, j, i] * PMAX_BEAM for j in range(N) if j != i)
        ub = den_ub + H_CHANNEL[k, i, i] * PMAX_BEAM
        return (1.0, max(1.0 + 1e-9, float(ub)))

    m.den = pyo.Var(m.I, m.K, bounds=den_bounds)
    m.num = pyo.Var(m.I, m.K, bounds=num_bounds)

    def con_den(mod, i, k):
        return mod.den[i, k] == 1.0 + sum(
            H_CHANNEL[k, j, i] * mod.p[j, k]
            for j in range(N) if j != i
        )

    def con_num(mod, i, k):
        return mod.num[i, k] == mod.den[i, k] + H_CHANNEL[k, i, i] * mod.p[i, k]

    m.con_den = pyo.Constraint(m.I, m.K, rule=con_den)
    m.con_num = pyo.Constraint(m.I, m.K, rule=con_num)

    # Capacity expression dalam Mbps:
    # C_i = BSC_MHZ/ln(2) * sum_k [ln(num[i,k]) - ln(den[i,k])]
    def cap_expr(mod, i):
        return sum(
            (BSC_MHZ / ln2) * (pyo.log(mod.num[i, k]) - pyo.log(mod.den[i, k]))
            for k in range(K)
        )

    # t[i] >= C_req_i - C_i(p)
    def con_usc(mod, i):
        return mod.t[i] >= C_REQ_MBPS[i] - cap_expr(mod, i)

    m.con_usc = pyo.Constraint(m.I, rule=con_usc)

    # Constraint daya per beam
    def con_beam_power(mod, i):
        return sum(mod.p[i, k] for k in range(K)) <= PMAX_BEAM

    m.con_beam_power = pyo.Constraint(m.I, rule=con_beam_power)

    # Constraint daya total satelit
    m.con_total_power = pyo.Constraint(
        expr=sum(m.p[i, k] for i in range(N) for k in range(K)) <= PMAX_TOT
    )

    # Objective: min sum_i t_i + w sum_i,k p_i,k
    m.obj = pyo.Objective(
        expr=sum(m.t[i] for i in range(N)) + W_WEIGHT * sum(m.p[i, k] for i in range(N) for k in range(K)),
        sense=pyo.minimize
    )

    solver = pyo.SolverFactory("scip", executable=SCIP_PATH)
    if not solver.available(exception_flag=False):
        raise RuntimeError(
            "SCIP tidak tersedia untuk Pyomo. Cek SCIP_PATH atau test scip.exe dari PowerShell."
        )

    # Options SCIP
    solver.options["limits/time"] = TIME_LIMIT_SEC
    solver.options["limits/gap"] = REL_GAP
    solver.options["numerics/feastol"] = 1e-6
    solver.options["display/verblevel"] = 4

    logfile = "scip_global_solver_fixed.log"
    if os.path.exists(logfile):
        try:
            os.remove(logfile)
        except OSError:
            pass

    start = time.time()
    print("\nMenjalankan SCIP... mohon tunggu.")
    results = solver.solve(m, tee=True, logfile=logfile)
    elapsed = time.time() - start

    # Ambil solusi
    p_star = np.zeros((N, K), dtype=float)
    for i in range(N):
        for k in range(K):
            val = pyo.value(m.p[i, k], exception=False)
            p_star[i, k] = 0.0 if val is None else max(float(val), 0.0)

    # Recompute objective secara numeric agar konsisten
    usc_val = usc_numeric_mbps(p_star)
    ptot_val = ptot_numeric(p_star)
    obj_val = objective_numeric_mbps(p_star)

    # Status
    solver_status = str(results.solver.status)
    termination = str(results.solver.termination_condition)
    nodes = parse_scip_nodes(logfile)
    gap = parse_scip_gap(logfile)

    # Warning jika p=0 masih muncul
    if ptot_val <= 1e-5 and obj_val >= objective_numeric_mbps(p_zero) - 1e-5:
        print("\nWARNING:")
        print("  SCIP masih menghasilkan solusi hampir p=0.")
        print("  Ini biasanya berarti SCIP berhenti di solusi trivial / time limit / nonlinear relaxation sulit.")
        print("  Cek status, gap, dan log solver. Coba perbesar TIME_LIMIT_SEC atau kecilkan N,K.")

    return {
        "solver": "SCIP",
        "p_star": p_star,
        "objective_mbps": obj_val,
        "usc_mbps": usc_val,
        "ptot_w": ptot_val,
        "runtime_s": elapsed,
        "nodes": nodes,
        "gap": gap,
        "status": solver_status,
        "termination": termination,
        "big_o": "Exponential worst-case due to spatial branch-and-bound for nonconvex NLP",
        "logfile": logfile,
    }

# =============================================================================
# LOG PARSING
# =============================================================================

def parse_scip_nodes(logfile: str) -> str:
    if not os.path.exists(logfile):
        return "N/A"
    text = open(logfile, "r", encoding="utf-8", errors="ignore").read()
    patterns = [
        r"Solving Nodes\s*:\s*([0-9]+)",
        r"Solving Nodes\s*:\s*([0-9,]+)",
        r"nodes\s*\(total\)\s*:\s*([0-9,]+)",
        r"Nodes\s*:\s*([0-9,]+)",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return m.group(1).replace(",", "")
    # Fallback: cari baris terakhir tabel SCIP yang punya format node count di kolom awal
    lines = [ln for ln in text.splitlines() if "|" in ln]
    if lines:
        for ln in reversed(lines):
            first = ln.split("|")[0].strip()
            if first.isdigit():
                return first
    return "see log"


def parse_scip_gap(logfile: str) -> str:
    if not os.path.exists(logfile):
        return "N/A"
    text = open(logfile, "r", encoding="utf-8", errors="ignore").read()
    patterns = [
        r"Gap\s*:\s*([0-9eE+\-.%]+)",
        r"gap\s*=\s*([0-9eE+\-.%]+)",
        r"primal-dual gap\s*:\s*([0-9eE+\-.%]+)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1]
    return "see log"

# =============================================================================
# OUTPUT UTILITIES
# =============================================================================

def print_result(res: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("HASIL GLOBAL SOLVER - SCIP")
    print("=" * 78)
    print(f"Status solver          : {res['status']}")
    print(f"Termination condition  : {res['termination']}")
    print(f"Big-O complexity       : {res['big_o']}")
    print(f"Computation time       : {res['runtime_s']:.4f} s")
    print(f"Number of nodes/iter   : {res['nodes']}")
    print(f"Optimality gap         : {res['gap']}")
    print(f"Optimal objective      : {res['objective_mbps']:.6f} Mbps-equivalent")
    print(f"USC                    : {res['usc_mbps']:.6f} Mbps")
    print(f"Total radiated power   : {res['ptot_w']:.6f} W")

    print("\nOptimal solution P* [W] as matrix (rows=Beam, columns=Subcarrier):")
    print_matrix(res["p_star"])


def print_matrix(mat: np.ndarray) -> None:
    header = "        " + "".join([f"SC{k+1:>10}" for k in range(mat.shape[1])])
    print(header)
    for i in range(mat.shape[0]):
        row = f"Beam {i+1:<2} " + "".join([f"{mat[i, k]:10.4f}" for k in range(mat.shape[1])])
        print(row)


def save_outputs(res: Dict[str, Any]) -> None:
    p = res["p_star"]

    # Save matrix CSV
    matrix_csv = "optimal_power_matrix_SCIP_fixed.csv"
    with open(matrix_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Beam/Subcarrier"] + [f"SC {k+1}" for k in range(K)])
        for i in range(N):
            writer.writerow([f"Beam {i+1}"] + [f"{p[i, k]:.8f}" for k in range(K)])

    # Save summary CSV
    summary_csv = "scip_global_summary_fixed.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Solver", res["solver"]])
        writer.writerow(["Big-O complexity", res["big_o"]])
        writer.writerow(["Computation time [s]", f"{res['runtime_s']:.8f}"])
        writer.writerow(["Number of iterations/nodes", res["nodes"]])
        writer.writerow(["Optimal objective [Mbps-equivalent]", f"{res['objective_mbps']:.8f}"])
        writer.writerow(["USC [Mbps]", f"{res['usc_mbps']:.8f}"])
        writer.writerow(["Total radiated power [W]", f"{res['ptot_w']:.8f}"])
        writer.writerow(["Solver status", res["status"]])
        writer.writerow(["Termination condition", res["termination"]])
        writer.writerow(["Optimality gap", res["gap"]])
        writer.writerow(["Logfile", res["logfile"]])

    # Save heatmap
    plot_png = "optimal_power_matrix_SCIP_fixed.png"
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        im = ax.imshow(p, aspect="auto")
        ax.set_title(f"Optimal Power Allocation - SCIP Global Solver\nN={N}, K={K}, w={W_WEIGHT:g} Mbps/W")
        ax.set_xlabel("Subcarrier")
        ax.set_ylabel("Beam")
        ax.set_xticks(np.arange(K))
        ax.set_yticks(np.arange(N))
        ax.set_xticklabels([f"SC {k+1}" for k in range(K)])
        ax.set_yticklabels([f"Beam {i+1}" for i in range(N)])

        # Tuliskan angka di sel
        vmax = float(np.max(p)) if np.max(p) > 0 else 1.0
        for i in range(N):
            for k in range(K):
                color = "white" if p[i, k] > 0.55 * vmax else "black"
                ax.text(k, i, f"{p[i, k]:.1f}", ha="center", va="center", color=color, fontsize=8)

        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Power (W)")
        fig.tight_layout()
        plt.savefig(plot_png, dpi=200, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"Gagal membuat plot heatmap: {e}")
        plot_png = None

    print("\nOutput files:")
    print(f"  - {matrix_csv}")
    print(f"  - {summary_csv}")
    if plot_png:
        print(f"  - {plot_png}")
    print(f"  - {res['logfile']}")

# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    try:
        result = solve_with_scip()
        print_result(result)
        save_outputs(result)

        print("\nCatatan untuk laporan:")
        print("  Optimal solution adalah matriks P*[beam, subcarrier] dalam satuan Watt.")
        print("  Optimal objective adalah nilai scalar f(P*) = USC(P*) + w P_tot(P*).")
        print("  Untuk memenuhi requirement 2 global solvers, SCIP saja belum cukup;")
        print("  tetapi script ini sudah fokus memperbaiki model SCIP terlebih dahulu.")

    except Exception as exc:
        print("\nERROR:")
        print(exc)
        print("\nChecklist:")
        print("  1) Pastikan Pyomo sudah terinstall:")
        print("     .\\.venv\\Scripts\\python.exe -m pip install pyomo numpy matplotlib")
        print("  2) Pastikan SCIP_PATH benar dan scip.exe bisa dijalankan.")
        print("  3) Jika model N=7,K=4 terlalu lama, kecilkan N,K di bagian CONFIG.")
