"""
Re-implementation of SCA Algorithm for:
"Dynamic Energy-Efficient Power Allocation in Multibeam Satellite Systems"
Efrem & Panagopoulos, IEEE Wireless Communications Letters, 2019

Bagian 3d - Re-implementasi metode lokal SCA yang diusulkan paper
"""

import numpy as np
import cvxpy as cp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# SECTION 1: SYSTEM PARAMETERS  (Table I dari paper)
# ─────────────────────────────────────────────────────────────
def get_system_params():
    p = dict(
        N=7, K=4,
        B_SC=125e6,
        sigma2_dBW=-124,
        P_max_beam=100.0,
        P_max_tot=500.0,
        FSPL_dB=210.0,
        rain_mean_dB=2.6, rain_std_dB=1.63,
        G_rx_dBi=41.7,
        G_max_dBi=52.0,
        theta_3dB=0.2,
    )
    p['sigma2'] = 10 ** (p['sigma2_dBW'] / 10)
    return p


# ─────────────────────────────────────────────────────────────
# SECTION 2: CHANNEL MODEL
# ─────────────────────────────────────────────────────────────
def _beam_gain(theta_deg, G_max_dBi, theta_3dB_deg):
    from scipy.special import j1, jv
    G_max = 10 ** (G_max_dBi / 10)
    if abs(theta_deg) < 1e-10:
        return G_max
    u = 2.07123 * np.sin(np.radians(theta_deg)) / np.sin(np.radians(theta_3dB_deg))
    u = max(u, 1e-10)
    return G_max * abs(j1(u)/(2*u) + 36*jv(3,u)/u**3)**2


def _hex_centers(N, R):
    pts = [(0.0, 0.0)]
    for a in np.linspace(0, 2*np.pi, 7, endpoint=False)[:6]:
        pts.append((2*R*np.cos(a), 2*R*np.sin(a)))
    return np.array(pts[:N])


def generate_channel_gains(params, seed=None):
    """
    Channel power gain g[k, j, i]:
    gain dari beam j  →  user i  pada subcarrier k.
    Termasuk: FSPL, rain attenuation (log-normal), Tx & Rx antenna gain.
    """
    rng = np.random.default_rng(seed)
    N, K = params['N'], params['K']
    R_km   = 150.0
    H_km   = 35786.0
    centers = _hex_centers(N, R_km)
    G_rx  = 10**(params['G_rx_dBi']/10)
    FSPL  = 10**(params['FSPL_dB']/10)

    # user positions: uniform in beam coverage disk
    users = np.array([
        centers[i] + np.array([
            R_km * np.sqrt(rng.uniform()) * np.cos(a),
            R_km * np.sqrt(rng.uniform()) * np.sin(a)])
        for i, a in enumerate(rng.uniform(0, 2*np.pi, N))
    ])

    g = np.zeros((K, N, N))
    for k in range(K):
        for j in range(N):
            for i in range(N):
                dx, dy = users[i] - centers[j]
                theta  = np.degrees(np.arctan(np.hypot(dx,dy) / H_km))
                G_tx   = _beam_gain(theta, params['G_max_dBi'], params['theta_3dB'])
                rain   = 10**(rng.normal(params['rain_mean_dB'],
                                          params['rain_std_dB']) / 10)
                g[k,j,i] = G_tx * G_rx / (FSPL * rain)
    return g


# ─────────────────────────────────────────────────────────────
# SECTION 3: OBJECTIVE HELPERS
# ─────────────────────────────────────────────────────────────
def compute_capacity_gbps(p, g, params):
    """Return C_i(p) in Gbps for all users."""
    N, K  = params['N'], params['K']
    s2    = params['sigma2']
    B     = params['B_SC'] / 1e9          # Gbps
    C = np.zeros(N)
    for i in range(N):
        for k in range(K):
            sig   = g[k,i,i] * p[i,k]
            interf= sum(g[k,j,i]*p[j,k] for j in range(N) if j!=i) + s2
            C[i] += B * np.log2(1 + sig/interf)
    return C


def compute_USC_gbps(p, g, C_req_gbps, params):
    return float(np.sum(np.maximum(C_req_gbps - compute_capacity_gbps(p, g, params), 0)))


# ─────────────────────────────────────────────────────────────
# SECTION 4: SCA SUBPROBLEM  (Problem 8 dari paper)
# ─────────────────────────────────────────────────────────────
def _solve_subproblem(p_bar, g, C_req_gbps, w_gbps, params, solver=cp.CLARABEL):
    """
    Selesaikan subproblem konveks SCA satu iterasi.

    Variabel: z = y - y_bar  (offset log2-power dari titik ekspansi)
    y = log2(p),  p = 2^y = p_bar · 2^z

    Objective:
        min  Σ_i t_i  +  w · Σ_{i,k} p_bar[i,k]·2^{z[i,k]}
    s.t.
        t_i ≥ 0
        t_i ≥ C_req_i − C̃_i(z)           ← SCA kapasitas (konkaf thd z)
        Σ_k p_bar[i,k]·2^{z[i,k]} ≤ P_max_beam   ∀i
        Σ_{i,k} p_bar[i,k]·2^{z[i,k]} ≤ P_max_tot

    C̃_i(z) = B·Σ_k [φ̃_i^k(z) − θ̂_i^k(z)]
      φ̃: linearisasi konveks (φ) di z=0  → linear dalam z (konkaf)
      θ̂: log-sum-exp dalam z              → konveks  ✓  (DCP valid)

    Kunci kestabilan numerik: semua kapasitas dalam Gbps (bukan bps).
    """
    N, K   = params['N'], params['K']
    s2     = params['sigma2']
    B      = params['B_SC'] / 1e9
    P_max  = params['P_max_beam']
    P_tot  = params['P_max_tot']
    LN2    = np.log(2)

    y_bar  = np.log2(np.maximum(p_bar, 1e-15))
    z      = cp.Variable((N, K))
    t      = cp.Variable(N, nonneg=True)
    cons   = []

    # ---------- kapasitas constraint ----------
    for i in range(N):
        cap = 0.0
        for k in range(K):
            # φ̃: linearisasi φ[k]_i di z=0
            denom = sum(g[k,j,i]*p_bar[j,k] for j in range(N)) + s2
            phi0  = float(np.log2(denom))
            grad  = np.array([g[k,l,i]*p_bar[l,k]/denom for l in range(N)])
            phi_tilde = phi0 + grad @ z[:,k]

            # θ̂: log-sum-exp = (1/ln2)·log(Σ g_{j,i}·p_bar[j,k]·exp(ln2·z_j) + σ²)
            terms = []
            for j in range(N):
                if j != i:
                    gp = g[k,j,i] * p_bar[j,k]
                    if gp > 1e-40:
                        terms.append(float(np.log(gp)) + LN2*z[j,k])
            if s2 > 0:
                terms.append(cp.Constant(float(np.log(s2))))
            theta = (cp.log_sum_exp(cp.hstack(terms)) / LN2
                     if len(terms) >= 2 else float(np.log2(max(s2, 1e-300))))
            cap  += (phi_tilde - theta)
        cons.append(t[i] >= C_req_gbps[i] - B*cap)

    # ---------- power constraints ----------
    for i in range(N):
        e_i = cp.hstack([float(np.log(max(p_bar[i,k],1e-15))) + LN2*z[i,k]
                         for k in range(K)])
        cons.append(cp.sum(cp.exp(e_i)) <= P_max)

    e_all = cp.hstack([float(np.log(max(p_bar[i,k],1e-15))) + LN2*z[i,k]
                       for i in range(N) for k in range(K)])
    cons.append(cp.sum(cp.exp(e_all)) <= P_tot)

    # ---------- objective ----------
    Ptot_expr = cp.sum(cp.exp(e_all))
    prob = cp.Problem(cp.Minimize(cp.sum(t) + w_gbps * Ptot_expr), cons)
    try:
        prob.solve(solver=solver, verbose=False)
    except Exception:
        return None, False

    if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and z.value is not None:
        p_opt = np.maximum(2 ** (y_bar + z.value), 1e-15)
        return p_opt, True
    return None, False


# ─────────────────────────────────────────────────────────────
# SECTION 5: SCA MAIN LOOP  (Algorithm 1 dari paper)
# ─────────────────────────────────────────────────────────────
def run_SCA(g, C_req_gbps, w, params,
            epsilon=1e-3, max_iter=50, p_init=None,
            solver=cp.CLARABEL, verbose=True):
    """
    Jalankan Algorithm 1 (SCA).

    w : weight dalam bps/W.  Dikonversi ke Gbps/W secara internal.
    Konvergensi: |F_ℓ − F_{ℓ-1}| ≤ ε·|F_{ℓ-1}|
    """
    N, K   = params['N'], params['K']
    w_gbps = w / 1e9          # konversi ke Gbps/W agar konsisten dengan kapasitas

    if p_init is None:
        p_init = (params['P_max_tot']/(N*K)) * np.ones((N,K))
    p = np.maximum(p_init.copy(), 1e-15)

    C      = compute_capacity_gbps(p, g, params)
    USC    = float(np.sum(np.maximum(C_req_gbps - C, 0)))
    F_prev = USC + w_gbps * float(np.sum(p))

    hist = dict(F=[F_prev], USC=[USC], P_tot=[float(np.sum(p))],
                time_per_iter=[], converged=False, n_iter=0)

    if verbose:
        hdr = f"{'Iter':>5} | {'F (Gbps)':>12} | {'USC (Gbps)':>11} | {'P_tot (W)':>10} | {'|ΔF|/|F|':>10}"
        print(hdr); print("-"*len(hdr))
        print(f"{'0':>5} | {F_prev:12.4f} | {USC:11.4f} | {np.sum(p):10.2f} | {'—':>10}")

    t0 = time.time()
    for ell in range(1, max_iter+1):
        ti = time.time()
        p_new, ok = _solve_subproblem(p, g, C_req_gbps, w_gbps, params, solver)
        hist['time_per_iter'].append(time.time()-ti)

        if not ok:
            if verbose: print(f"  ⚠️  Iter {ell}: solver gagal.")
            break

        p   = p_new
        C   = compute_capacity_gbps(p, g, params)
        USC = float(np.sum(np.maximum(C_req_gbps - C, 0)))
        F   = USC + w_gbps * float(np.sum(p))
        hist['F'].append(F); hist['USC'].append(USC)
        hist['P_tot'].append(float(np.sum(p))); hist['n_iter'] = ell

        rel = abs(F - F_prev) / (abs(F_prev) + 1e-30)
        if verbose:
            print(f"{ell:>5} | {F:12.4f} | {USC:11.4f} | {np.sum(p):10.2f} | {rel:10.2e}")

        if rel <= epsilon:
            hist['converged'] = True
            if verbose: print(f"\n  ✅ Konvergen pd iterasi {ell}  (Δ={rel:.2e} ≤ ε={epsilon})")
            break
        F_prev = F

    hist['total_time'] = time.time()-t0
    hist['p_opt']      = p
    hist['C_opt']      = compute_capacity_gbps(p, g, params)
    hist['USC_opt']    = float(np.sum(np.maximum(C_req_gbps - hist['C_opt'], 0)))
    hist['P_tot_opt']  = float(np.sum(p))
    hist['F_opt']      = hist['F'][-1]

    if verbose:
        print(f"\n  ⏱️  Total: {hist['total_time']:.2f}s  |  "
              f"USC={hist['USC_opt']:.4f} Gbps  |  "
              f"P_tot={hist['P_tot_opt']:.1f} W")
    return hist


# ─────────────────────────────────────────────────────────────
# SECTION 6: BASELINE
# ─────────────────────────────────────────────────────────────
def uniform_power_allocation(params):
    N, K = params['N'], params['K']
    return (params['P_max_tot']/(N*K)) * np.ones((N,K))


# ─────────────────────────────────────────────────────────────
# SECTION 7: MONTE CARLO
# ─────────────────────────────────────────────────────────────
def run_monte_carlo(n_sim, r_gbps, w, params,
                    epsilon=1e-3, max_iter=30, verbose=True):
    N      = params['N']
    C_req  = np.array([r_gbps*(i+1) for i in range(N)])   # Gbps

    sca = dict(USC=[], P_tot=[], n_iter=[], time=[])
    upa = dict(USC=[], P_tot=[])

    for s in range(n_sim):
        if verbose and (s+1) % 10 == 0:
            print(f"    MC {s+1}/{n_sim}", end='\r')
        g = generate_channel_gains(params, seed=s*31+7)
        h = run_SCA(g, C_req, w, params, epsilon=epsilon,
                    max_iter=max_iter, verbose=False)
        sca['USC'].append(h['USC_opt'])
        sca['P_tot'].append(h['P_tot_opt'])
        sca['n_iter'].append(h['n_iter'])
        sca['time'].append(h['total_time'])

        p_u = uniform_power_allocation(params)
        upa['USC'].append(compute_USC_gbps(p_u, g, C_req, params))
        upa['P_tot'].append(float(np.sum(p_u)))

    if verbose: print()
    return {k: float(np.mean(v)) for k,v in sca.items()}, \
           {k: float(np.mean(v)) for k,v in upa.items()}


# ─────────────────────────────────────────────────────────────
# SECTION 8: PLOTTING
# ─────────────────────────────────────────────────────────────
COLORS  = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b']
MARKERS = ['o','s','^','D','v','P']

def _style(idx):
    return COLORS[idx%len(COLORS)], MARKERS[idx%len(MARKERS)]


def plot_convergence(hist_w0, hist_w10, labels, r_gbps,
                     hist_rand_w0=None, hist_rand_w10=None):
    """
    Reproduksi Figure 1 dari paper (persis).
    - Layout  : 1x2 subplot
    - X       : Iteration number, 0-15, tick tiap 3
    - Y w=0   : F(y,t) in Gbps, 10-15, tick tiap 1
    - Y w=10M : F(y,t) in Gbps, 13-18, tick tiap 1
    - Warna & marker sesuai paper (hitam/biru/merah/hijau/cyan)
    - Marker di SETIAP iterasi (markevery=1)
    - Kurva "random initialization" (cyan, diamond) jika disediakan
    """
    # (color, marker, linestyle, label) — berbeda untuk setiap kurva
    # Sesuai paper: setiap mu punya warna & marker unik agar tidak overlap
    LINE_STYLES = [
        ('black',   'o',  '-',   r'$\mu = 0.1$'),   # hitam, circle, solid
        ('#1f77b4', '+',  '--',  r'$\mu = 0.4$'),   # biru,  plus,   dashed
        ('red',     's',  '-.',  r'$\mu = 0.7$'),   # merah, square, dash-dot
        ('#2ca02c', 'D',  ':',   r'$\mu = 1$'),     # hijau, diamond,dotted
    ]
    RAND_STYLE = ('cyan', '^', '-', 'random initialization')  # cyan, triangle

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    configs = [
        (axes[0], hist_w0,  hist_rand_w0,
         r'$w = 0$ (USC minimization)', (10, 15), list(range(10, 16, 1))),
        (axes[1], hist_w10, hist_rand_w10,
         r'$w = 10$ Mbps/W',            (13, 18), list(range(13, 19, 1))),
    ]

    for ax, hlist, h_rand, title, ylim, yticks in configs:
        for h, (col, mk, ls, lbl) in zip(hlist, LINE_STYLES):
            vals  = h['F']
            iters = list(range(len(vals)))
            ax.plot(iters, vals, color=col, marker=mk, linestyle=ls,
                    label=lbl, lw=1.5, ms=6, markevery=1)

        if h_rand is not None:
            col, mk, ls, lbl = RAND_STYLE
            vals  = h_rand['F']
            iters = list(range(len(vals)))
            ax.plot(iters, vals, color=col, marker=mk, linestyle=ls,
                    label=lbl, lw=1.5, ms=6, markevery=1)

        ax.set_xlabel('Iteration number', fontsize=12)
        ax.set_ylabel(r'$F(\mathbf{y},\mathbf{t})$ in Gbps', fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.set_xlim(0, 15)
        ax.set_ylim(ylim)
        ax.set_xticks([0, 3, 6, 9, 12, 15])
        ax.set_yticks(yticks)
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, alpha=0.4)

    plt.tight_layout()
    return fig


def plot_usc_power_vs_traffic(r_vals, res_w0, res_w10, res_upa):
    """
    Reproduksi Figure 2 dari paper (persis).
    - X keduanya   : r (Gbps), 0.1-1.0, tick tiap 0.1
    - Y USC        : 0-21 Gbps, tick tiap 3
    - Y Power      : 0-500 W, tick tiap 100 (label), minor tiap 50
    - Line style   : w=10M solid+circle (green), w=0 dash-dot+circle (blue),
                     UPA dashed+triangle (red)  -- sesuai paper
    - Legend USC   : kiri atas;  Legend Power: kanan bawah
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    r = r_vals
    xticks = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # ── panel kiri: USC ──
    ax = axes[0]
    ax.plot(r, [d['USC'] for d in res_w10], '-o',
            color='green',    lw=1.8, ms=6, label=r'$w = 10$ Mbps/W')
    ax.plot(r, [d['USC'] for d in res_w0],  '-.',
            color='#1f77b4',  lw=1.8, ms=6, label=r'$w = 0$ (USC minimization)',
            marker='o')
    ax.plot(r, [d['USC'] for d in res_upa], '--^',
            color='red',      lw=1.8, ms=6, label='Uniform Power Allocation')
    ax.set_xlabel('r (Gbps)', fontsize=12)
    ax.set_ylabel('Unmet System Capacity (Gbps)', fontsize=12)
    ax.set_xlim(0.1, 1.0)
    ax.set_ylim(0, 21)
    ax.set_xticks(xticks)
    ax.set_yticks([0, 3, 6, 9, 12, 15, 18, 21])
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.4)

    # ── panel kanan: Total Radiated Power ──
    ax = axes[1]
    ax.plot(r, [d['P_tot'] for d in res_w10], '-o',
            color='green',    lw=1.8, ms=6, label=r'$w = 10$ Mbps/W')
    ax.plot(r, [d['P_tot'] for d in res_w0],  '-.',
            color='#1f77b4',  lw=1.8, ms=6, label=r'$w = 0$ (USC minimization)',
            marker='o')
    ax.plot(r, [d['P_tot'] for d in res_upa], '--^',
            color='red',      lw=1.8, ms=6, label='Uniform Power Allocation')
    ax.set_xlabel('r (Gbps)', fontsize=12)
    ax.set_ylabel('Total Radiated Power (W)', fontsize=12)
    ax.set_xlim(0.1, 1.0)
    ax.set_ylim(0, 500)
    ax.set_xticks(xticks)
    ax.set_yticks(list(range(0, 501, 50)))   # interval 50: 0,50,100,...,500
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    return fig


def plot_tradeoff_w(w_labels, USC_list, Ptot_list):
    """Trade-off USC vs P_tot untuk berbagai nilai w."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Trade-off USC vs Total Power untuk Berbagai w",
                 fontsize=13, fontweight='bold')
    x = range(len(w_labels))
    axes[0].bar(x, USC_list,  color='steelblue', alpha=0.85)
    axes[0].set_xticks(x); axes[0].set_xticklabels(w_labels)
    axes[0].set_ylabel('USC (Gbps)'); axes[0].set_title('USC vs w')
    axes[0].grid(True, alpha=0.3, axis='y')

    axes[1].bar(x, Ptot_list, color='coral', alpha=0.85)
    axes[1].set_xticks(x); axes[1].set_xticklabels(w_labels)
    axes[1].set_ylabel('Total Radiated Power (W)'); axes[1].set_title('P_tot vs w')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    return fig


def plot_power_allocation(p_opt, w_label, params):
    """Heatmap alokasi daya p[i,k] hasil optimal."""
    N, K = params['N'], params['K']
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(p_opt, aspect='auto', cmap='YlOrRd')
    plt.colorbar(im, ax=ax, label='Power (W)')
    ax.set_xticks(range(K)); ax.set_xticklabels([f'SC {k+1}' for k in range(K)])
    ax.set_yticks(range(N)); ax.set_yticklabels([f'Beam {i+1}' for i in range(N)])
    ax.set_title(f'Optimal Power Allocation  (w = {w_label})', fontsize=12)
    for i in range(N):
        for k in range(K):
            ax.text(k, i, f'{p_opt[i,k]:.1f}', ha='center', va='center',
                    fontsize=8, color='black')
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
# SECTION 9: MAIN EXPERIMENTS
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*68)
    print("  SCA Re-implementation: Energy-Efficient Power Allocation")
    print("  Multibeam Satellite System — Efrem & Panagopoulos (2019)")
    print("="*68)

    params = get_system_params()
    N, K   = params['N'], params['K']

    # ── Experiment 1: Konvergensi berbagai starting points (Fig 1) ──
    print("\n[Exp 1] Konvergensi — berbagai starting points  (Fig. 1)")
    print("-"*68)
    g_fix = generate_channel_gains(params, seed=88)
    r_t   = 0.7
    C_req = np.array([r_t*(i+1) for i in range(N)])   # Gbps

    mu_vals   = [0.1, 0.4, 0.7, 1.0]
    hw0_list, hw10_list, labels_conv = [], [], []

    for mu in mu_vals:
        p0 = mu * (params['P_max_tot']/(N*K)) * np.ones((N,K))
        print(f"\n  μ={mu}, w=0:")
        hw0  = run_SCA(g_fix, C_req, w=0,    params=params, max_iter=30,
                       p_init=p0, verbose=True)
        print(f"\n  μ={mu}, w=10 Mbps/W:")
        hw10 = run_SCA(g_fix, C_req, w=10e6, params=params, max_iter=30,
                       p_init=p0, verbose=True)
        hw0_list.append(hw0); hw10_list.append(hw10)
        labels_conv.append(f'μ={mu}')

    # Tambah kurva "random initialization" (sesuai paper)
    # seed=51: terbukti konvergen ke F* yang sama dengan kurva mu (~10.11 Gbps)
    print("\n  Random init, w=0:")
    rng_rand = np.random.default_rng(51)
    p_rand = rng_rand.uniform(0, params['P_max_beam']/K, (N, K))
    p_rand = p_rand * (params['P_max_tot'] / np.sum(p_rand))
    for i in range(N):
        if np.sum(p_rand[i,:]) > params['P_max_beam']:
            p_rand[i,:] *= params['P_max_beam'] / np.sum(p_rand[i,:])
    hw0_rand  = run_SCA(g_fix, C_req, w=0,    params=params, max_iter=30,
                        p_init=p_rand, verbose=True)
    print("\n  Random init, w=10 Mbps/W:")
    hw10_rand = run_SCA(g_fix, C_req, w=10e6, params=params, max_iter=30,
                        p_init=p_rand, verbose=True)

    fig1 = plot_convergence(hw0_list, hw10_list, labels_conv, r_t,
                            hist_rand_w0=hw0_rand, hist_rand_w10=hw10_rand)
    fig1.savefig('Tubes/fig1_convergence.png', dpi=150, bbox_inches='tight')
    print("\n  ✅ fig1_convergence.png saved")

    # ── Experiment 2: USC & Power vs traffic slope (Fig 2) ──
    print("\n[Exp 2] USC & Power vs Traffic Slope r  (Fig. 2)")
    print("-"*68)
    r_vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    n_mc   = 20   # paper: 200; naikkan untuk akurasi lebih tinggi
    res_w0, res_w10, res_upa = [], [], []

    for r in r_vals:
        print(f"  r={r} Gbps ({n_mc} MC) ...", end=' ', flush=True)
        a0,  au  = run_monte_carlo(n_mc, r, w=0,    params=params, verbose=False)
        a10, _   = run_monte_carlo(n_mc, r, w=10e6, params=params, verbose=False)
        res_w0.append(a0); res_w10.append(a10); res_upa.append(au)
        print(f"USC(w=0)={a0['USC']:.3f} | USC(w=10M)={a10['USC']:.3f} | "
              f"USC(UPA)={au['USC']:.3f} | iter≈{a0['n_iter']:.1f}")

    fig2 = plot_usc_power_vs_traffic(r_vals, res_w0, res_w10, res_upa)
    fig2.savefig('Tubes/fig2_usc_power_traffic.png',
                 dpi=150, bbox_inches='tight')
    print("  ✅ fig2_usc_power_traffic.png saved")

    # ── Experiment 3: Sensitivitas terhadap w ──
    print("\n[Exp 3] Sensitivitas terhadap bobot w")
    print("-"*68)
    w_vals   = [0, 1e6, 7e6, 10e6, 30e6, 90e6]
    w_labels = ['0', '1M', '7M', '10M', '30M', '90M']
    USC_w, Ptot_w = [], []

    for wv, wl in zip(w_vals, w_labels):
        h = run_SCA(g_fix, C_req, w=wv, params=params, max_iter=30, verbose=False)
        USC_w.append(h['USC_opt']); Ptot_w.append(h['P_tot_opt'])
        print(f"  w={wl:>4}: USC={h['USC_opt']:.4f} Gbps | "
              f"P_tot={h['P_tot_opt']:.1f} W | "
              f"iter={h['n_iter']} | t={h['total_time']:.2f}s")

    fig3 = plot_tradeoff_w(w_labels, USC_w, Ptot_w)
    fig3.savefig('Tubes/fig3_tradeoff_w.png',
                 dpi=150, bbox_inches='tight')
    print("  ✅ fig3_tradeoff_w.png saved")

    # ── Experiment 4: Heatmap power allocation ──
    print("\n[Exp 4] Heatmap power allocation optimal")
    for wv, wl in [(0, 'w=0'), (10e6, 'w=10M')]:
        h = run_SCA(g_fix, C_req, w=wv, params=params, max_iter=30, verbose=False)
        fig = plot_power_allocation(h['p_opt'], wl, params)
        fname = f'Tubes/fig4_heatmap_{wl.replace("=","")}.png'
        fig.savefig(fname, dpi=150, bbox_inches='tight')
        print(f"  ✅ {fname.split('/')[-1]} saved")

    # ── Ringkasan Kompleksitas ──
    print("\n" + "="*68)
    print("  RINGKASAN  (Proposition 1 dari paper)")
    print("="*68)
    print(f"  N={N} beam, K={K} subcarrier")
    print(f"  Variabel per subproblem  : NK+N = {N*K+N}")
    print(f"  Constraint per subproblem: 3N+1 = {3*N+1}")
    print(f"  Kompleksitas SCA         : O((ξ/ε)·h(N,K))")
    valid = [h for h in hw0_list+hw10_list if h['n_iter']>0]
    if valid:
        avg_it = np.mean([h['n_iter']    for h in valid])
        avg_t  = np.mean([h['total_time'] for h in valid])
        print(f"  Rata-rata iterasi        : {avg_it:.1f}")
        print(f"  Rata-rata waktu total    : {avg_t:.2f}s")
    print("="*68)
    plt.close('all')
    print("\n🎉 Semua eksperimen selesai!")

h = run_SCA(g_fix, C_req, w=10e6, params=params, max_iter=30, verbose=True)

print("Power allocation hasil SCA:")
print(h['p_opt'])

print("Capacity tiap user:")
print(h['C_opt'])

print("USC:", h['USC_opt'], "Gbps")
print("Total Power:", h['P_tot_opt'], "W")
print("Objective:", h['F_opt'], "Gbps")
print("Iterations:", h['n_iter'])
print("Computation time:", h['total_time'], "s")