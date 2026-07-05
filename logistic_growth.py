#!/usr/bin/env python3
"""
Proyeksi Pertumbuhan Demografi & Kalkulasi Beban Sumber Daya
Kota Tangerang Selatan — Regresi Logistik (Komputasi Matriks)
dan Integrasi Kuadratur Gauss

Penyusun: koolkar • Tahun: 2026
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
# DATA
# ============================================================
years = np.array([2010.0, 2020.0, 2021.0, 2023.0, 2024.0])
pop   = np.array([1290322.0, 1354350.0, 1365688.0, 1404785.0, 1429529.0])
t0ref = 2010.0
t = years - t0ref

# DKB 2025 untuk validasi (tidak dipakai fitting)
dkb_year = 2025.0
dkb_pop  = 1474311.0

ss_tot = np.sum((pop - pop.mean())**2)
area = 164.85  # km2

print("=" * 70)
print("PROYEKSI PERTUMBUHAN DEMOGRAFI & KALKULASI BEBAN SAMPAH")
print("KOTA TANGERANG SELATAN")
print("=" * 70)

# ============================================================
# (A) GAUSS-NEWTON: ESTIMASI 3 PARAMETER (K, A, r)
# ============================================================
print("\n" + "=" * 70)
print("A. GAUSS-NEWTON — ESTIMASI 3 PARAMETER (K, A, r)")
print("=" * 70)

def logistic(th, t):
    K, A, r = th
    return K / (1.0 + A * np.exp(-r * t))

def jacobian(th, t):
    K, A, r = th
    E = np.exp(-r * t)
    den = 1.0 + A * E
    return np.column_stack([
        1.0 / den,
        -K * E / den**2,
        K * A * t * E / den**2
    ])

def gauss_newton(th0, t, y, iters=200, lam=1e-3):
    th = np.array(th0, float)
    for k in range(iters):
        res = y - logistic(th, t)
        J = jacobian(th, t)
        H = J.T @ J + lam * np.eye(3)
        d = np.linalg.solve(H, J.T @ res)
        th = th + d
        if np.linalg.norm(d) < 1e-9 * (np.linalg.norm(th) + 1e-9):
            break
    return th, k + 1

th0 = [3e6, 1.0, 0.02]
th_est, n_iter = gauss_newton(th0, t, pop)
K_gn, A_gn, r_gn = th_est
pred_gn = logistic(th_est, t)
res_gn = pop - pred_gn
R2_gn = 1 - np.sum(res_gn**2) / ss_tot
rmse_gn = np.sqrt(np.mean(res_gn**2))

print(f"  Iterasi konvergen: {n_iter}")
print(f"  K  = {K_gn:>10.0f} jiwa")
print(f"  A  = {A_gn:>10.4f}")
print(f"  r  = {r_gn:>10.6f} /tahun")
print(f"  R² = {R2_gn:>10.4f}")
print(f"  RMSE = {rmse_gn:>10.0f} jiwa")

# Profiling SSE terhadap K
print("\n  --- Profiling SSE vs K ---")
K_grid = np.linspace(1.5e6, 6e6, 100)
sse_grid = []
for Kc in K_grid:
    z = np.log(pop / (Kc - pop))
    X = np.column_stack([np.ones_like(t), t])
    beta = np.linalg.solve(X.T @ X, X.T @ z)
    A_opt = np.exp(-beta[0])
    r_opt = beta[1]
    pred_c = Kc / (1.0 + A_opt * np.exp(-r_opt * t))
    sse_grid.append(np.sum((pop - pred_c)**2))
sse_grid = np.array(sse_grid)
print(f"  SSE pada K=1.5juta: {sse_grid[0]:.2e}")
print(f"  SSE pada K=6.0juta: {sse_grid[-1]:.2e}")
print(f"  SSE menurun monoton -> K tidak teridentifikasi unik")
print("  >> K ditetapkan dari daya dukung tata ruang.")

# ============================================================
# (B) LINEARISASI + PERSAMAAN NORMAL (K tetap dari daya dukung)
# ============================================================
print("\n" + "=" * 70)
print("B. MODEL LOGISTIK DENGAN K DARI DAYA DUKUNG TATA RUANG")
print("=" * 70)

def linfit(K, t, y):
    z = np.log(y / (K - y))
    X = np.column_stack([np.ones_like(t), t])
    beta = np.linalg.solve(X.T @ X, X.T @ z)
    b0, r = beta
    A = np.exp(-b0)
    pred = K / (1.0 + A * np.exp(-r * t))
    R2 = 1 - np.sum((y - pred)**2) / ss_tot
    rmse = np.sqrt(np.mean((y - pred)**2))
    return A, r, R2, rmse

# Tiga skenario
scenarios = {
    'Konservatif': 10000,
    'Moderat (kerja)': 12000,
    'Tinggi': 15000,
}

results = {}
for name, rho in scenarios.items():
    K_val = rho * area
    A_val, r_val, R2_val, rmse_val = linfit(K_val, t, pop)
    results[name] = {'K': K_val, 'A': A_val, 'r': r_val, 'R2': R2_val, 'RMSE': rmse_val}
    print(f"\n  {name}:")
    print(f"    rho_maks = {rho} jiwa/km2")
    print(f"    K = {rho} x {area} = {K_val:>9.0f} jiwa")
    print(f"    r = {r_val:>8.5f} /tahun")
    print(f"    A = {A_val:>8.4f}")
    print(f"    R2 = {R2_val:>7.4f}")
    print(f"    RMSE = {rmse_val:>7.0f} jiwa")

# Model kerja: skenario moderat
mod = results['Moderat (kerja)']
K_mod = mod['K']
A_mod = mod['A']
r_mod = mod['r']
P = lambda yr: K_mod / (1.0 + A_mod * np.exp(-r_mod * (yr - t0ref)))
print(f"\n  Model kerja: P(t) = {K_mod:.0f} / (1 + {A_mod:.4f} e^(-{r_mod:.5f} (t-2010)))")

# Titik belok
t_star = t0ref + np.log(A_mod) / r_mod
print(f"  Titik belok (inflection): t* = {t_star:.0f}")

# ============================================================
# (C) PROYEKSI PENDUDUK 2025-2035
# ============================================================
print("\n" + "=" * 70)
print("C. PROYEKSI PENDUDUK 2025-2035 & LAJU TIMBULAN SAMPAH")
print("=" * 70)

c = 0.72 * 365.25 / 1000.0  # ton/jiwa/tahun
print(f"  Koefisien timbulan sampah: c = {c:.5f} ton/jiwa/tahun")

proj_years = np.array([2025, 2027, 2030, 2033, 2035])
print(f"\n  {'Tahun':>8s}  {'Penduduk (jiwa)':>18s}  {'W(t) (ton/tahun)':>20s}")
print(f"  {'-'*8}  {'-'*18}  {'-'*20}")
for yr in proj_years:
    p_val = P(yr)
    w_val = c * p_val
    print(f"  {int(yr):>8d}  {p_val:>18,.0f}  {w_val:>20,.3f}")

# Pertumbuhan 2024 ke 2035
p2024 = P(2024)
p2035 = P(2035)
growth_pct = (p2035 - p2024) / p2024 * 100
print(f"\n  Pertumbuhan 2024-2035: {growth_pct:.2f}%")

# ============================================================
# (D) KUADRATUR GAUSS-LEGENDRE 3 TITIK
# ============================================================
print("\n" + "=" * 70)
print("D. INTEGRASI BEBAN TIMBULAN SAMPAH 2025-2035")
print("    Kuadratur Gauss-Legendre 3 Titik")
print("=" * 70)

nodes = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
w     = np.array([5/9, 8/9, 5/9])

def gauss3(f, a, b):
    xm, xr = 0.5 * (b + a), 0.5 * (b - a)
    return xr * np.sum([wi * f(xm + xr * xi) for xi, wi in zip(nodes, w)])

def simpson3(f, a, b):
    h = (b - a) / 2
    x = [a, a + h, b]
    return h / 3 * (f(x[0]) + 4 * f(x[1]) + f(x[2]))

def trapezoidal3(f, a, b):
    h = (b - a) / 2
    x = [a, a + h, b]
    return h / 2 * (f(x[0]) + 2 * f(x[1]) + f(x[2]))

W = lambda yr: c * P(yr)
a_int, b_int = 2025.0, 2035.0

# Solusi analitik eksak
def intP_exact(a, b, K, r, A, t0):
    return (K / r) * np.log((np.exp(r * (b - t0)) + A) / (np.exp(r * (a - t0)) + A))

W_exact = c * intP_exact(a_int, b_int, K_mod, r_mod, A_mod, t0ref)

W_gauss3 = gauss3(W, a_int, b_int)
W_simp   = simpson3(W, a_int, b_int)
W_trap   = trapezoidal3(W, a_int, b_int)

print(f"\n  Abscissa & Bobot Gauss 3 titik:")
print(f"  {'i':>3s}  {'Tahun':>10s}  {'Bobot w_i':>10s}  {'W(t_i) (ton/th)':>20s}")
print(f"  {'-'*3}  {'-'*10}  {'-'*10}  {'-'*20}")
for i, (xi, wi) in enumerate(zip(nodes, w), 1):
    ti = 0.5 * (b_int + a_int) + 0.5 * (b_int - a_int) * xi
    print(f"  {i:>3d}  {ti:>10.3f}  {wi:>10.6f}  {W(ti):>20,.2f}")

print(f"\n  Hasil integrasi:")
print(f"  {'Metode':>25s}  {'Hasil (ton)':>18s}  {'Galat abs (ton)':>18s}  {'Galat rel':>12s}")
print(f"  {'-'*25}  {'-'*18}  {'-'*18}  {'-'*12}")
print(f"  {'Analitik eksak':>25s}  {W_exact:>18,.4f}  {'':>18s}  {'':>12s}")
print(f"  {'Gauss 3 titik':>25s}  {W_gauss3:>18,.4f}  {abs(W_gauss3 - W_exact):>18.4e}  {abs(W_gauss3 - W_exact)/W_exact:>12.2e}")
print(f"  {'Simpson 1/3 (3 titik)':>25s}  {W_simp:>18,.4f}  {abs(W_simp - W_exact):>18.4f}  {abs(W_simp - W_exact)/W_exact:>12.2e}")
print(f"  {'Trapesium (3 titik)':>25s}  {W_trap:>18,.2f}  {abs(W_trap - W_exact):>18.2f}  {abs(W_trap - W_exact)/W_exact:>12.2e}")

# Uji konvergensi komposit Gauss 3 titik
print(f"\n  Uji konvergensi (Gauss 3 titik komposit):")
print(f"  {'n panel':>8s}  {'Hasil (ton)':>20s}  {'Galat abs (ton)':>20s}")
print(f"  {'-'*8}  {'-'*20}  {'-'*20}")
for n in [1, 2, 4, 8]:
    def gauss3_composite(f, a, b, n):
        h = (b - a) / n
        total = 0.0
        for i in range(n):
            ai = a + i * h
            bi = ai + h
            total += gauss3(f, ai, bi)
        return total
    W_comp = gauss3_composite(W, a_int, b_int, n)
    err = abs(W_comp - W_exact)
    print(f"  {n:>8d}  {W_comp:>20.6f}  {err:>20.2e}")

print(f"\n  Akumulasi total: +/-{W_exact / 1e6:.3f} juta ton sampah")
print(f"  Laju rata-rata: +/-{W_exact / 10 / 365.25:.1f} ton/hari")
print(f"                   +/-{W_exact / 10:.0f} ton/tahun")

# ============================================================
# (E) VISUALISASI
# ============================================================
print("\n" + "=" * 70)
print("E. VISUALISASI")
print("=" * 70)

plt.rcParams.update({'font.size': 11, 'figure.dpi': 150})
x_fine = np.linspace(2010, 2035, 300)

# --- FIGURE 1: S-Curve ---
fig1, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(x_fine, P(x_fine), 'b-', linewidth=2, label='Model logistik (K=1,98 juta)')
ax1.scatter(years, pop / 1e6, color='red', s=80, zorder=5, label='Data BPS (fit)')
ax1.scatter(dkb_year, dkb_pop / 1e6, color='orange', s=80, marker='^', zorder=5, label='DKB 2025 (validasi)')
ax1.axhline(y=K_mod / 1e6, color='gray', linestyle='--', linewidth=1, label=f'Carrying capacity K={K_mod/1e6:.2f} juta')
ax1.axvline(x=t_star, color='green', linestyle=':', linewidth=1, alpha=0.7, label=f'Titik belok ~{t_star:.0f}')
ax1.set_xlabel('Tahun')
ax1.set_ylabel('Penduduk (juta jiwa)')
ax1.set_title('Gambar 4.1 - Kurva-S Logistik Pertumbuhan Penduduk\nKota Tangerang Selatan')
ax1.legend()
ax1.grid(True, alpha=0.3)
fig1.tight_layout()
fig1.savefig('fig1_scurve.png')
print("  Fig 1 (S-Curve) -> fig1_scurve.png")

# --- FIGURE 2: Sensitivity Analysis ---
fig2, ax2 = plt.subplots(figsize=(8, 5))
colors = {'Konservatif': '#1f77b4', 'Moderat (kerja)': '#ff7f0e', 'Tinggi': '#2ca02c'}
for name, res in results.items():
    Kc = res['K']; Ac = res['A']; rc = res['r']
    Pc = lambda yr, Kc=Kc, Ac=Ac, rc=rc: Kc / (1.0 + Ac * np.exp(-rc * (yr - t0ref)))
    ax2.plot(x_fine, Pc(x_fine) / 1e6, color=colors[name], linewidth=2, label=f"{name} (K={Kc/1e3:.0f}K)")
ax2.scatter(years, pop / 1e6, color='red', s=80, zorder=5, label='Data BPS')
ax2.scatter(dkb_year, dkb_pop / 1e6, color='orange', s=80, marker='^', zorder=5, label='DKB 2025')
ax2.set_xlabel('Tahun')
ax2.set_ylabel('Penduduk (juta jiwa)')
ax2.set_title('Gambar 4.2 - Analisis Sensitivitas Tiga Skenario\nCarrying Capacity')
ax2.legend()
ax2.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig('fig2_sensitivity.png')
print("  Fig 2 (Sensitivity) -> fig2_sensitivity.png")

# --- FIGURE 3: Integral ---
fig3, ax3 = plt.subplots(figsize=(8, 5))
ax3.fill_between(x_fine, W(x_fine) / 1e6, alpha=0.15, color='green', label='Luas area = akumulasi sampah')
ax3.plot(x_fine, W(x_fine) / 1e6, 'g-', linewidth=2, label='Laju timbulan W(t)')
# Gauss 3 titik abscissa
for xi, wi in zip(nodes, w):
    ti = 0.5 * (b_int + a_int) + 0.5 * (b_int - a_int) * xi
    ax3.axvline(x=ti, color='purple', linestyle='--', linewidth=1, alpha=0.6)
    ax3.plot(ti, W(ti) / 1e6, 's', color='purple', markersize=8)
    ax3.annotate(f't={ti:.2f}', xy=(ti, W(ti) / 1e6), xytext=(5, 10),
                 textcoords='offset points', fontsize=9, color='purple')
ax3.set_xlabel('Tahun')
ax3.set_ylabel('Laju timbulan sampah (juta ton/tahun)')
ax3.set_title('Gambar 4.3 - Integrasi Kuadratur Gauss 3 Titik\nLuas di Bawah Kurva W(t) = c x P(t)')
ax3.legend()
ax3.grid(True, alpha=0.3)
fig3.tight_layout()
fig3.savefig('fig3_integral.png')
print("  Fig 3 (Integral) -> fig3_integral.png")

print("\n" + "=" * 70)
print("SELESAI.")
print("=" * 70)

# Output ringkas
print(f"\n\nRINGKASAN:")
print(f"  Model kerja: P(t) = {K_mod:.0f} / (1 + {A_mod:.4f} e^(-{r_mod:.5f} (t-2010)))")
print(f"  R^2 = {mod['R2']:.4f}, RMSE = {mod['RMSE']:.0f} jiwa")
print(f"  W_total (2025-2035) = {W_exact:.2f} ton = {W_exact/1e6:.4f} juta ton")
print(f"  Galat Gauss 3 titik = {abs(W_gauss3 - W_exact):.4e} ton (rel. {abs(W_gauss3 - W_exact)/W_exact:.4e})")
