"""
ET4244 Final Project - Global Solver Couenne only
Dynamic Energy-Efficient Power Allocation in Multibeam Satellite Systems

Output yang dihasilkan:
  1) Big-O complexity
  2) computation time
  3) number of iterations / branch-and-bound nodes
  4) optimal solution dalam bentuk matriks P*[beam, subcarrier]
  5) optimal objective value
  6) USC dan total radiated power
  7) heatmap optimal_power_matrix_COUENNE_fixed.png
  8) file CSV optimal_power_matrix_COUENNE_fixed.csv dan couenne_global_summary_fixed.csv

Catatan:
  - Pyomo = framework/modeling tool.
  - Couenne = global solver nonconvex NLP/MINLP.
  - Model menggunakan skala Mbps agar lebih stabil secara numerik.
"""

import os
import re
import csv
import time
import math
import warnings

import numpy as np
import pyomo.environ as pyo

warnings.filterwarnings("ignore")

# ============================================================================
#  PATH SOLVER COUENNE
#  Sesuaikan dengan lokasi couenne.exe di laptop.
# ============================================================================
COUENNE_PATH = r"C:\Users\Muthia\Documents\OPTIM\coin-module.mswin64\ampl.mswin64\couenne.exe"

# ============================================================================
#  PARAMETER MODEL
#  Mengikuti paper, dengan skala Mbps agar global solver lebih stabil.
# ============================================================================
N = 2                       # jumlah beam/user untuk global solver agar feasible
K = 2                       # jumlah subcarrier untuk global solver agar feasible
BSC_MHZ = 125.0             # bandwidth per subcarrier dalam MHz -> kapasitas Mbps
SIGMA2_DBW = -124.0         # thermal noise power dalam dBW
SIGMA2 = 10 ** (SIGMA2_DBW / 10.0)
PMAX_BEAM = 100.0           # batas daya maksimum per beam (W)
PMAX_TOT = 500.0            # batas daya total satelit (W)
W_WEIGHT = 10.0             # w = 10 Mbps/W
TRAFFIC_SLOPE_MBPS = 700.0  # r = 0.7 Gbps = 700 Mbps
TIME_LIMIT_SECONDS = 300    # batas waktu Couenne, dalam detik
REL_GAP_TOL = 1e-4          # relative gap tolerance
ABS_GAP_TOL = 2.0            # absolute gap tolerance dalam Mbps-equivalent
NODE_LIMIT = 200000          # batas node agar Couenne berhenti dan output matrix keluar

# C_req_i = r * i, i = 1..N, dalam Mbps
C_REQ = np.array([TRAFFIC_SLOPE_MBPS * (i + 1) for i in range(N)], dtype=float)

# Reproducible channel, sama konsepnya dengan code SCIP/SCA sebelumnya
np.random.seed(42)


def build_channel_gain():
    """
    G[k,j,i] = channel power gain beam-j ke user-i pada subcarrier-k.
    Channel disederhanakan dari parameter paper:
      - FSPL = 210 dB
      - max satellite gain = 52 dBi
      - user antenna gain = 41.7 dBi
      - rain attenuation ~ Normal(2.6, 1.63)
      - interference link dibuat sekitar 20 dB lebih lemah.
    """
    G = np.zeros((K, N, N), dtype=float)
    for k in range(K):
        for j in range(N):
            for i in range(N):
                rain = np.random.normal(2.6, 1.63)
                if j == i:
                    loss_db = 210.0 - 52.0 - 41.7 + rain
                else:
                    loss_db = 210.0 - 52.0 + 20.0 - 41.7 + rain
                G[k, j, i] = 10 ** (-loss_db / 10.0)
    return G


G_CHANNEL = build_channel_gain()

# Normalisasi channel terhadap noise:
# SINR = (Gii*p_i) / (sum Gji*p_j + sigma2)
#      = (Hii*p_i) / (1 + sum Hji*p_j), dengan H = G/sigma2.
H_CHANNEL = G_CHANNEL / SIGMA2


# ============================================================================
#  FUNGSI EVALUASI NUMERIK UNTUK OUTPUT
# ============================================================================
def capacity_mbps_np(p_matrix, i):
    """Kapasitas user-i dalam Mbps."""
    cap = 0.0
    for k in range(K):
        den = 1.0 + sum(H_CHANNEL[k, j, i] * p_matrix[j, k] for j in range(N) if j != i)
        num = den + H_CHANNEL[k, i, i] * p_matrix[i, k]
        cap += BSC_MHZ * math.log(num / den, 2.0)
    return cap


def usc_mbps_np(p_matrix):
    """Unmet System Capacity dalam Mbps."""
    return float(sum(max(C_REQ[i] - capacity_mbps_np(p_matrix, i), 0.0) for i in range(N)))


def ptot_np(p_matrix):
    """Total radiated power dalam Watt."""
    return float(np.sum(p_matrix))


def objective_np(p_matrix):
    """Objective dalam Mbps-equivalent: USC + w*Ptot."""
    return usc_mbps_np(p_matrix) + W_WEIGHT * ptot_np(p_matrix)


def make_initial_power():
    """Initial feasible solution agar solver tidak mulai dari solusi random/trivial."""
    p0 = min(PMAX_BEAM / K, PMAX_TOT / (N * K))
    return 0.90 * p0 * np.ones((N, K), dtype=float)


# ============================================================================
#  MODEL PYOMO UNTUK COUENNE
# ============================================================================
def build_pyomo_model():
    model = pyo.ConcreteModel(name="ET4244_Couenne_Global_Power_Allocation")

    model.I = pyo.RangeSet(0, N - 1)
    model.Kset = pyo.RangeSet(0, K - 1)

    # Variabel keputusan utama: p[i,k] = transmit power beam-i pada SC-k
    model.p = pyo.Var(model.I, model.Kset, domain=pyo.NonNegativeReals, bounds=(0.0, PMAX_BEAM))

    # Variabel bantu epigraph untuk USC
    model.t = pyo.Var(model.I, domain=pyo.NonNegativeReals)

    # Variabel bantu untuk membuat log(num/den) lebih stabil
    # den[i,k] = 1 + interference/noise
    # num[i,k] = den[i,k] + signal/noise
    model.den = pyo.Var(model.I, model.Kset, domain=pyo.PositiveReals, bounds=(1.0, None))
    model.num = pyo.Var(model.I, model.Kset, domain=pyo.PositiveReals, bounds=(1.0, None))

    # ------------------------------------------------------------------------
    # Inisialisasi feasible
    # ------------------------------------------------------------------------
    p_init = make_initial_power()
    for i in range(N):
        for k in range(K):
            model.p[i, k].value = float(p_init[i, k])

    for i in range(N):
        for k in range(K):
            den_val = 1.0 + sum(H_CHANNEL[k, j, i] * p_init[j, k] for j in range(N) if j != i)
            num_val = den_val + H_CHANNEL[k, i, i] * p_init[i, k]
            model.den[i, k].value = float(max(den_val, 1.0))
            model.num[i, k].value = float(max(num_val, model.den[i, k].value))
        model.t[i].value = max(C_REQ[i] - capacity_mbps_np(p_init, i), 0.0)

    # ------------------------------------------------------------------------
    # Constraint: den dan num
    # ------------------------------------------------------------------------
    def den_rule(m, i, k):
        return m.den[i, k] == 1.0 + sum(H_CHANNEL[k, j, i] * m.p[j, k] for j in range(N) if j != i)

    def num_rule(m, i, k):
        return m.num[i, k] == m.den[i, k] + H_CHANNEL[k, i, i] * m.p[i, k]

    model.den_con = pyo.Constraint(model.I, model.Kset, rule=den_rule)
    model.num_con = pyo.Constraint(model.I, model.Kset, rule=num_rule)

    # ------------------------------------------------------------------------
    # Capacity C_i(p) = BSC * sum_k log2(num/den)
    #                  = BSC/ln(2) * sum_k [ln(num)-ln(den)]
    # ------------------------------------------------------------------------
    ln2 = math.log(2.0)

    def capacity_expr(m, i):
        return sum((BSC_MHZ / ln2) * (pyo.log(m.num[i, k]) - pyo.log(m.den[i, k])) for k in range(K))

    # t_i >= C_req_i - C_i(p)
    def usc_epi_rule(m, i):
        return m.t[i] >= C_REQ[i] - capacity_expr(m, i)

    model.usc_epi = pyo.Constraint(model.I, rule=usc_epi_rule)

    # Batas daya per beam: sum_k p[i,k] <= Pmax_i
    def beam_power_rule(m, i):
        return sum(m.p[i, k] for k in m.Kset) <= PMAX_BEAM

    model.beam_power = pyo.Constraint(model.I, rule=beam_power_rule)

    # Batas daya total satelit
    model.total_power = pyo.Constraint(
        expr=sum(model.p[i, k] for i in model.I for k in model.Kset) <= PMAX_TOT
    )

    # Objective: min sum_i t_i + w * sum_i,k p[i,k]
    model.obj = pyo.Objective(
        expr=sum(model.t[i] for i in model.I)
        + W_WEIGHT * sum(model.p[i, k] for i in model.I for k in model.Kset),
        sense=pyo.minimize,
    )

    return model


# ============================================================================
#  SOLVER COUENNE
# ============================================================================
def solve_with_couenne():
    if not os.path.isfile(COUENNE_PATH):
        raise FileNotFoundError(
            f"couenne.exe tidak ditemukan di path:\n{COUENNE_PATH}\n"
            "Periksa kembali COUENNE_PATH di bagian atas file Python."
        )

    model = build_pyomo_model()

    # Pyomo mengenali Couenne sebagai ASL solver. Biasanya SolverFactory('couenne') cukup.
    solver = pyo.SolverFactory("couenne", executable=COUENNE_PATH)
    if not solver.available(exception_flag=False):
        # fallback untuk beberapa instalasi ASL
        solver = pyo.SolverFactory("asl", executable=COUENNE_PATH)

    if not solver.available(exception_flag=False):
        raise RuntimeError(
            "Couenne tidak tersedia untuk Pyomo. Coba jalankan manual:\n"
            f'  & "{COUENNE_PATH}" -v\n'
            "Jika gagal, kemungkinan file .dll pendukung Couenne belum lengkap atau path salah."
        )

    # =====================================================================
    # Robust Couenne/Bonmin options
    # =====================================================================
    # Catatan:
    # - bonmin.time_limit kadang tidak cukup kalau hanya ditaruh di solver.options.
    # - Karena Couenne dari AMPL/ASL membaca environment variable couenne_options,
    #   kita set juga melalui os.environ agar lebih pasti.
    # - allowable_fraction_gap dipakai agar solver berhenti saat relative gap kecil.
    # - allowable_gap dipakai agar solver berhenti saat absolute gap sudah kecil.
    option_string = (
        f"bonmin.time_limit={TIME_LIMIT_SECONDS} "
        f"bonmin.allowable_fraction_gap={REL_GAP_TOL} "
        f"bonmin.allowable_gap={ABS_GAP_TOL} "
        f"bonmin.node_limit={NODE_LIMIT}"
    )
    os.environ["couenne_options"] = option_string

    solver.options["bonmin.time_limit"] = TIME_LIMIT_SECONDS
    solver.options["bonmin.allowable_fraction_gap"] = REL_GAP_TOL
    solver.options["bonmin.allowable_gap"] = ABS_GAP_TOL
    solver.options["bonmin.node_limit"] = NODE_LIMIT

    print(f"Couenne options: {option_string}")
    print(f"Target stop: time <= {TIME_LIMIT_SECONDS}s, abs gap <= {ABS_GAP_TOL}, node <= {NODE_LIMIT}")

    log_file = "couenne_global_solver_fixed.log"
    start = time.time()
    solver.options_file = "couenne.opt"
    results = solver.solve(model, tee=True, logfile=log_file)
    elapsed = time.time() - start

    p_opt = np.array([[pyo.value(model.p[i, k]) for k in range(K)] for i in range(N)], dtype=float)
    p_opt = np.nan_to_num(p_opt, nan=0.0, posinf=0.0, neginf=0.0)
    p_opt = np.clip(p_opt, 0.0, None)

    status = str(results.solver.status)
    termination = str(results.solver.termination_condition)

    nodes, gap = parse_couenne_log(log_file)

    summary = {
        "solver": "Couenne",
        "status": status,
        "termination_condition": termination,
        "big_o_complexity": "Exponential worst-case due to spatial branch-and-bound for nonconvex NLP",
        "computation_time_seconds": elapsed,
        "number_of_nodes_or_iterations": nodes,
        "optimality_gap_from_log": gap,
        "optimal_objective_mbps_equivalent": objective_np(p_opt),
        "usc_mbps": usc_mbps_np(p_opt),
        "total_radiated_power_watt": ptot_np(p_opt),
        "optimal_solution_matrix_watt": p_opt,
        "log_file": log_file,
    }

    return summary


# ============================================================================
#  PARSE LOG COUENNE
# ============================================================================
def parse_couenne_log(log_file):
    nodes = "N/A"
    gap = "N/A"

    if not os.path.isfile(log_file):
        return nodes, gap

    text = open(log_file, "r", encoding="utf-8", errors="ignore").read()

    # Beberapa format log Couenne/Bonmin berbeda-beda, jadi regex dibuat longgar.
    node_patterns = [
        r"Total\s+nodes\s*[:=]\s*([0-9]+)",
        r"Nodes\s*[:=]\s*([0-9]+)",
        r"Enumerated\s+nodes\s*[:=]\s*([0-9]+)",
        r"Number\s+of\s+nodes\s*[:=]\s*([0-9]+)",
    ]
    for pat in node_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            nodes = m.group(1)
            break

    gap_patterns = [
        r"gap\s*[:=]\s*([0-9eE+\-.%]+)",
        r"Optimality\s+gap\s*[:=]\s*([0-9eE+\-.%]+)",
        r"allowable_gap\s*[:=]\s*([0-9eE+\-.%]+)",
    ]
    for pat in gap_patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            gap = matches[-1]
            break

    # Parse progress line seperti:
    # Cbc0010I After 686900 nodes, ... 1576.2896 best solution, best possible 1576.2829
    progress = re.findall(
        r"After\s+([0-9]+)\s+nodes.*?([0-9eE+\-.]+)\s+best solution,\s+best possible\s+([0-9eE+\-.]+)",
        text,
        flags=re.IGNORECASE,
    )
    if progress:
        last_nodes, best_sol, best_possible = progress[-1]
        nodes = last_nodes
        try:
            best_sol_f = float(best_sol)
            best_possible_f = float(best_possible)
            rel_gap = abs(best_sol_f - best_possible_f) / max(abs(best_sol_f), 1e-12) * 100.0
            gap = f"{rel_gap:.6f}%  (best={best_sol_f:.6f}, bound={best_possible_f:.6f})"
        except Exception:
            gap = f"best={best_sol}, bound={best_possible}"

    return nodes, gap


# ============================================================================
#  OUTPUT: PRINT, CSV, HEATMAP
# ============================================================================
def save_matrix_csv(p_matrix, filename="optimal_power_matrix_COUENNE_fixed.csv"):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Beam/SC"] + [f"SC {k+1}" for k in range(K)])
        for i in range(N):
            writer.writerow([f"Beam {i+1}"] + [f"{p_matrix[i, k]:.6f}" for k in range(K)])


def save_summary_csv(summary, filename="couenne_global_summary_fixed.csv"):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value"])
        for key, value in summary.items():
            if key == "optimal_solution_matrix_watt":
                writer.writerow([key, np.array2string(value, precision=6, separator=",")])
            else:
                writer.writerow([key, value])


def plot_heatmap(p_matrix, filename="optimal_power_matrix_COUENNE_fixed.png"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib belum terinstall. Install dengan: pip install matplotlib")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(p_matrix, aspect="auto")

    ax.set_title(f"Optimal Power Allocation - Couenne Global Solver (w = {W_WEIGHT:.0f} Mbps/W)")
    ax.set_xlabel("Subcarrier")
    ax.set_ylabel("Beam")
    ax.set_xticks(range(K))
    ax.set_xticklabels([f"SC {k+1}" for k in range(K)])
    ax.set_yticks(range(N))
    ax.set_yticklabels([f"Beam {i+1}" for i in range(N)])

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Power (W)")

    for i in range(N):
        for k in range(K):
            ax.text(k, i, f"{p_matrix[i, k]:.1f}", ha="center", va="center", fontsize=8)

    fig.tight_layout()
    plt.savefig(filename, dpi=180, bbox_inches="tight")
    print(f"Heatmap disimpan: {filename}")


def print_summary(summary):
    p_matrix = summary["optimal_solution_matrix_watt"]

    print("\n" + "=" * 78)
    print("HASIL GLOBAL SOLVER - COUENNE")
    print("=" * 78)
    print(f"Status solver          : {summary['status']}")
    print(f"Termination condition  : {summary['termination_condition']}")
    print(f"Big-O complexity       : {summary['big_o_complexity']}")
    print(f"Computation time       : {summary['computation_time_seconds']:.4f} s")
    print(f"Number of nodes/iter   : {summary['number_of_nodes_or_iterations']}")
    print(f"Optimality gap         : {summary['optimality_gap_from_log']}")
    print(f"Optimal objective      : {summary['optimal_objective_mbps_equivalent']:.6f} Mbps-equivalent")
    print(f"USC                    : {summary['usc_mbps']:.6f} Mbps")
    print(f"Total radiated power   : {summary['total_radiated_power_watt']:.6f} W")

    print("\nOptimal solution matrix P*[beam, subcarrier] dalam Watt:")
    header = "            " + "".join([f"SC {k+1:>9}" for k in range(K)])
    print(header)
    for i in range(N):
        row = f"Beam {i+1:<3} " + "".join([f"{p_matrix[i, k]:10.4f}" for k in range(K)])
        print(row)

    print("\nFile output:")
    print("  - optimal_power_matrix_COUENNE_fixed.png")
    print("  - optimal_power_matrix_COUENNE_fixed.csv")
    print("  - couenne_global_summary_fixed.csv")
    print("  - couenne_global_solver_fixed.log")
    print("=" * 78)


# ============================================================================
#  MAIN
# ============================================================================
if __name__ == "__main__":
    print("\nET4244 - Couenne Global Solver Only")
    print(f"N = {N}, K = {K}, w = {W_WEIGHT} Mbps/W")
    print(f"Couenne path: {COUENNE_PATH}")

    try:
        summary = solve_with_couenne()
        print_summary(summary)
        save_matrix_csv(summary["optimal_solution_matrix_watt"])
        save_summary_csv(summary)
        plot_heatmap(summary["optimal_solution_matrix_watt"])
    except Exception as exc:
        print("\n[ERROR] Couenne gagal dijalankan.")
        print(str(exc))
        print("\nChecklist perbaikan:")
        print("1. Pastikan path COUENNE_PATH benar dan file couenne.exe ada.")
        print(f'   Test manual: & "{COUENNE_PATH}" -v')
        print("2. Pastikan semua file .dll dari folder Couenne tetap satu folder dengan couenne.exe.")
        print("3. Pastikan Pyomo terinstall di .venv:")
        print("   .\\.venv\\Scripts\\python.exe -m pip install pyomo numpy matplotlib")
        print("4. Kalau option bonmin.time_limit ditolak, comment bagian solver.options di kode.")
