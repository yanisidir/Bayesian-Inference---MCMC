#!/usr/bin/env python
# coding: utf-8

import numpy as np
from numpy import load
from scipy.stats import norm
import matplotlib.pyplot as plt
import emcee
from getdist import MCSamples, plots
from scipy.optimize import curve_fit, minimize
from scipy.linalg import cho_factor, cho_solve, solve_triangular  # <-- ajout solve_triangular
import time
from pathlib import Path

# ---------- CodeCarbon (fallback si non installé) ----------
try:
    from codecarbon import EmissionsTracker
    CODECARBON_OK = True
except Exception:
    CODECARBON_OK = False
    class EmissionsTracker:
        def __init__(self, *a, **k): pass
        def start(self): pass
        def stop(self): pass
        @property
        def final_emissions(self): return 0.0

# =========================
# Chargement des données
# =========================
# ⚠️ adapte le chemin si besoin
data = load('data/mydata.npz')
PSD = data["psd"]   # PSD du bruit (longueur N)
y   = data["y"]     # données observées (longueur N)
f   = data["f"]     # fréquences associées à la PSD (non utilisée ici)
r   = data["r"]     # rayons (kpc)
std = 1e-3          # écart-type du bruit blanc pour générer le bruit coloré

N = len(PSD)
assert len(y) == N == len(r), "Les longueurs de PSD, y et r doivent coïncider."

out = Path("figures")
out.mkdir(exist_ok=True)

# =========================
# Fonctions utiles
# =========================
def generate_bruit_colore(psd, std):
    """ Génère un bruit coloré à partir d'un bruit blanc et du PSD. """
    b_blanc = np.random.normal(0.0, std, len(psd))
    X = np.fft.fft(b_blanc)
    x_col = np.fft.ifft(X * np.sqrt(psd))
    return np.real(x_col)

def covar(psd, std, M):
    """ Estime la covariance du bruit coloré par moyenne de M réalisations. """
    N = len(psd)
    C = np.zeros((N, N))
    for _ in range(M):
        bc = generate_bruit_colore(psd, std)
        C += np.outer(bc, bc)
    C /= M
    return C

def modele(r, rp, rho0, A, mu, sig):
    """ Profil NFW généralisé + gaussienne. """
    a, b, c = 1.1, 5.5, 0.31
    rho = rho0 / ((r / rp)**c * (1.0 + (r / rp)**a)**((b - c) / a))
    return rho + A * norm.pdf(r, mu, sig)

# ---- Priors ----
def log_prior(theta):
    rp, rho0, A, mu, sig = theta
    if 10 < rp < 5000 and 0 < rho0 < 2000 and 0 < A < 100 and 100 < mu < 5000 and 1 < sig < 1000:
        return 0.0
    return -np.inf

# Likelihood quadratique avec Cholesky: pas d'inversion explicite
def quadform_via_cholesky(resid, cho_fac):
    # (r^T C^{-1} r) via cho_solve
    sol = cho_solve(cho_fac, resid, check_finite=False)
    return resid @ sol

def log_likelihood(theta, r, y, cho_fac):
    rp, rho0, A, mu, sig = theta
    m = modele(r, rp, rho0, A, mu, sig)
    resid = y - m
    return -0.5 * quadform_via_cholesky(resid, cho_fac)  # log|C| omis (C fixe)

def log_probability(theta, r, y, cho_fac):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, r, y, cho_fac)

def gelman_rubin(chains_M_N_D):
    """
    Gelman-Rubin (R̂). Entrée (M, N, D): M chaînes, N pas, D paramètres.
    Retourne un vecteur R̂ de taille D.
    """
    M, N, D = chains_M_N_D.shape
    means = chains_M_N_D.mean(axis=1)           # (M, D)
    mean_tot = means.mean(axis=0)               # (D,)
    B = (N / (M - 1)) * np.sum((means - mean_tot)**2, axis=0)
    W = np.mean(np.var(chains_M_N_D, axis=1, ddof=1), axis=0)
    V_hat = ((N - 1) / N) * W + (B / N) * (M + 1) / M
    R_hat = np.sqrt(V_hat / W)                  # <-- correction: racine
    return R_hat

# =========================
# Visualisation données
# =========================
plt.figure(figsize=(8,5))
plt.plot(r, y, lw=1.0)
plt.xscale("log")
plt.xlabel("r (kpc, log scale)")
plt.ylabel("y")
plt.title("Profil observé y(r)")
plt.grid(True, which="both", linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(out /"emcee_data_profile.png", dpi=300)
plt.close()

# =========================
# Covariance (stabilisée + Cholesky)
# =========================
M_cov = 10000  # estimation un peu plus stable
t0_cov = time.time()
C = covar(PSD, std, M_cov)

# Jitter adaptatif pour conditionnement numérique
eps = 1e-12 * (np.trace(C)/len(C))
C_jit = C + eps * np.eye(N)

# Factorisation de Cholesky (plus stable que l'inversion)
cho_fac = cho_factor(C_jit, lower=True, check_finite=False)
t1_cov = time.time()
print(f"[Covariance] Estimation + Cholesky: {t1_cov - t0_cov:.2f} s (M={M_cov}, eps={eps:.2e})")

# =========================
# MLE pour initialisation (diagonal comme point de départ)
# =========================
parametre_initiaux = {'rp': 200.0, 'rho0': 0.1, 'A': 20.0, 'mu': 1500.0, 'sig': 300.0}
p0 = np.array(list(parametre_initiaux.values()))
sigma_diag = np.sqrt(np.diag(C_jit))
popt_diag, pcov_diag = curve_fit(modele, r, y, p0=p0, sigma=sigma_diag, absolute_sigma=True)
print("[MLE-diag] popt (approx):", {k: float(v) for k, v in zip(['rp','rho0','A','mu','sig'], popt_diag)})

# =========================
# MLE-GLS cohérent avec C complet (via cho_solve)
# =========================
def chi2_full(theta, r, y, cho_fac):
    rp, rho0, A, mu, sig = theta
    m = modele(r, rp, rho0, A, mu, sig)
    resid = y - m
    return quadform_via_cholesky(resid, cho_fac)

bounds = [(10, 5000), (1e-12, 2000), (1e-12, 100), (100, 5000), (1, 1000)]
x0 = np.clip(popt_diag, [b[0] for b in bounds], [b[1] for b in bounds])  # point de départ
res_gls = minimize(chi2_full, x0, args=(r, y, cho_fac), bounds=bounds, method="L-BFGS-B")
popt_gls = res_gls.x
print("[MLE-GLS full C] popt:", {k: float(v) for k, v in zip(['rp','rho0','A','mu','sig'], popt_gls)})

# =========================
# Initialisation emcee (autour du MLE-GLS)
# =========================
n_dim = p0.size
n_walkers = 50
n_steps   = 10000
burn_in   = int(0.1 * n_steps)

rel_spread = np.array([0.05, 0.3, 0.2, 0.03, 0.1])
pos = popt_gls * (1 + rel_spread * np.random.randn(n_walkers, n_dim))

# =========================
# Run emcee + Emissions
# =========================
tracker = EmissionsTracker()
tracker.start()
t0 = time.time()

sampler = emcee.EnsembleSampler(n_walkers, n_dim, log_probability, args=(r, y, cho_fac))
sampler.run_mcmc(pos, n_steps, progress=True)

t1 = time.time()
tracker.stop()
em_kg = getattr(tracker, "final_emissions", 0.0)

print(f"[emcee] Temps total: {t1 - t0:.2f} s | Émissions ~ {em_kg:.3e} kg CO2eq")
if not CODECARBON_OK:
    print("codecarbon indisponible : émissions affichées à 0 (fallback).")

# =========================
# Convergence (Gelman–Rubin corrigé) + ESS
# =========================
chains_N_W_D = sampler.get_chain(discard=burn_in)
chains_M_N_D = np.transpose(chains_N_W_D, (1, 0, 2))     # (M, N, D)
R_hat = gelman_rubin(chains_M_N_D)
print("R̂ par paramètre:", R_hat)
if np.all(R_hat < 1.03):
    print("Convergence (R̂ < 1.03) pour tous les paramètres.")
else:
    print("Convergence non atteinte pour au moins un paramètre (R̂ ≥ 1.03).")

# ESS (no thinning)
try:
    tau = sampler.get_autocorr_time(tol=0)
    ess = (n_walkers * (n_steps - burn_in)) / (2 * tau)
    print("Temps d'autocorrélation estimé (par paramètre):", tau)
    print("ESS par paramètre:", ess)
except Exception as e:
    print("Impossible de calculer le temps d'autocorrélation/ESS:", repr(e))
    tau = None

# =========================
# Autocorrélation (plots)
# =========================
param_names = ['rp', 'rho0', 'A', 'mu', 'sig']
nN, nW, nD = chains_N_W_D.shape
for j in range(nD):
    plt.figure(figsize=(8,5))
    for i in range(nW):
        ac = emcee.autocorr.function_1d(chains_N_W_D[:, i, j])
        plt.plot(np.arange(1, ac.size + 1), ac, alpha=0.5)
    plt.xscale('log')
    plt.xlabel('MCMC step')
    plt.ylabel('Autocorrelation')
    plt.title(f'Autocorrélation — paramètre {param_names[j]}')
    plt.grid(True, which='both', ls='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(out / f"emcee_autocorr_param{j+1}.png", dpi=300)
    plt.close()

# =========================
# Échantillons finaux (burn-in, pas de thinning)
# =========================
samples = sampler.get_chain(discard=burn_in, flat=True)
print(f"Échantillons finaux: {samples.shape[0]} points conservés (thin=1).")

# =========================
# MAP (approx) et Médianes + Intervalles
# =========================
logp = sampler.get_log_prob(discard=burn_in, flat=True)
map_theta = samples[np.argmax(logp)]
q16, q50, q84 = np.percentile(samples, [16, 50, 84], axis=0)

print("\n--- Résumé postérieur ---")
for k, med, lo, hi in zip(param_names, q50, q16, q84):
    print(f"{k}: {med:.6g}  [{lo:.6g}, {hi:.6g}]  (médiane ±68%)")
print("MAP (approx):", dict(zip(param_names, map(float, map_theta))))

# =========================
# Sanity check : résidus blanchis (vrai blanchiment)
# =========================
# Pour blanchir: si C = L L^T (Cholesky), z = L^{-1} r.
L = cho_fac[0]  # matrice triangulaire inférieure
resid_med = y - modele(r, *q50)
z = solve_triangular(L, resid_med, lower=True, check_finite=False)
print("\nVar(residus blanchis) ≈", float(np.var(z)))  # ~1 attendu si tout est cohérent

# =========================
# MLE vs MCMC: triangle plot (optionnel)
# =========================
mle_samps = np.random.multivariate_normal(popt_diag, pcov_diag, size=10000)

mcmc_samples = MCSamples(samples=samples,   names=param_names, labels=param_names, label='EMCEE')
mle_samples  = MCSamples(samples=mle_samps, names=param_names, labels=param_names, label='MLE (diag approx)')

g = plots.get_subplot_plotter()
g.triangle_plot([mcmc_samples, mle_samples],
                param_names,
                filled=True,
                legend_labels=['EMCEE', 'MLE (diag)'],
                legend_loc='upper right',
                line_args=[{'ls':'--', 'color':'tab:green'},
                           {'lw':2, 'color':'tab:blue'}],
                contour_colors=['tab:green','tab:blue'],
                title_limit=1)
plt.suptitle('Confidence Contours: EMCEE vs MLE (diag approx)', y=0.92)
plt.savefig(out / 'emcee_vs_mle_triangle.png', dpi=300, bbox_inches='tight')
plt.close()

# =========================
# Récapitulatif final
# =========================
print("\nParamètres EMCEE (médiane):", dict(zip(param_names, map(float, q50))))
print("Paramètres EMCEE (MAP):    ", dict(zip(param_names, map(float, map_theta))))
print("Paramètres MLE-GLS (fullC):", dict(zip(param_names, map(float, popt_gls))))
print("Paramètres MLE (diag):     ", dict(zip(param_names, map(float, popt_diag))))
