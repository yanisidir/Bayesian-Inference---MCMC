#!/usr/bin/env python
# coding: utf-8

import numpy as np
from numpy import load
from scipy.stats import norm
import matplotlib.pyplot as plt
import time

from pathlib import Path

out = Path("figures")
out.mkdir(exist_ok=True)

# --- CodeCarbon (fallback si non installé) ---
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
data = load('data/mydata.npz')
PSD = data["psd"]   # PSD du bruit (longueur N)
y   = data["y"]     # données observées (longueur N)
f   = data["f"]     # fréquences associées à la PSD
r   = data["r"]     # rayons (kpc)
std = 1e-3          # écart-type du bruit blanc générateur

# =========================
# Fonctions utiles
# =========================
def generate_bruit_colore(psd: np.ndarray) -> np.ndarray:
    """ Génère un bruit coloré (longueur N=len(psd)) via filtrage spectral. """
    b_blanc = np.random.normal(0.0, std, len(psd))
    B = np.fft.fft(b_blanc)
    x = np.fft.ifft(B * np.sqrt(psd))
    return np.real(x)

def covar(psd: np.ndarray, M: int) -> np.ndarray:
    """ Estime la matrice de covariance par moyenne de M réalisations de bruit coloré. """
    N = len(psd)
    C = np.zeros((N, N))
    for _ in range(M):
        bc = generate_bruit_colore(psd)
        C += np.outer(bc, bc)
    C /= M
    return C

def modele(r: np.ndarray, rp: float, rho0: float, A: float, mu: float, sig: float) -> np.ndarray:
    """ Profil NFW généralisé + pic gaussien (ordre des paramètres cohérent partout). """
    a, b, c = 1.1, 5.5, 0.31
    rho = rho0 / ((r / rp) ** c * (1.0 + (r / rp) ** a) ** ((b - c) / a))
    glx = rho + A * norm.pdf(r, mu, sig)
    return glx

# --- Proposition gaussienne centrée (g(θ'|θ)) ---
def propose(theta_i: np.ndarray, rel_step: float = 0.01) -> np.ndarray:
    """
    Propose un nouveau vecteur θ' ~ N(θ_i, (rel_step*|θ_i|)^2).
    Si un param vaut 0, on prend une échelle absolue min.
    """
    scale = rel_step * np.maximum(np.abs(theta_i), 1e-6)
    return np.random.normal(theta_i, scale)

# --- Prior uniformes (0 si OK, -inf sinon) ---
def log_prior(theta: np.ndarray) -> float:
    """
    Bornes raisonnables d'après les ordres de grandeur utilisés :
    rp   ~ [10, 5000] (kpc)   ; rho0 ~ (0, 2000)
    A    ~ (0, 100)           ; mu   ~ (100, 5000)
    sig  ~ (1, 1000)
    """
    rp, rho0, A, mu, sig = theta
    if 10 < rp < 5000 and 0 < rho0 < 2000 and 0 < A < 100 and 100 < mu < 5000 and 1 < sig < 1000:
        return 0.0
    return -np.inf

# --- Log-vraisemblance (avec covariance complète) ---
def log_likelihood(theta: np.ndarray, r: np.ndarray, y: np.ndarray, inv_cov: np.ndarray) -> float:
    rp, rho0, A, mu, sig = theta
    m = modele(r, rp, rho0, A, mu, sig)
    resid = y - m
    return -0.5 * (resid.T @ (inv_cov @ resid))

# --- Log(acceptance ratio) ---
def log_acceptance(theta_prop: np.ndarray, theta_cur: np.ndarray, r: np.ndarray, y: np.ndarray, inv_cov: np.ndarray) -> float:
    lp_prop = log_prior(theta_prop)
    if not np.isfinite(lp_prop):
        return -np.inf
    lp_cur  = log_prior(theta_cur)
    ll_prop = log_likelihood(theta_prop, r, y, inv_cov)
    ll_cur  = log_likelihood(theta_cur,  r, y, inv_cov)
    return (lp_prop + ll_prop) - (lp_cur + ll_cur)

def accept_or_reject(log_alpha: float, theta_prop: np.ndarray, theta_cur: np.ndarray) -> np.ndarray:
    if np.log(np.random.uniform()) < log_alpha:
        return theta_prop
    return theta_cur

# --- Métropolis-Hastings (une chaîne) ---
def metropolis_hastings(theta0: np.ndarray, r: np.ndarray, y: np.ndarray, inv_cov: np.ndarray,
                        n_steps: int, rel_step: float = 0.01) -> np.ndarray:
    thetas = np.empty((n_steps + 1, theta0.size))
    thetas[0] = theta0
    cur = theta0.copy()
    for i in range(1, n_steps + 1):
        prop = propose(cur, rel_step=rel_step)
        la = log_acceptance(prop, cur, r, y, inv_cov)
        cur = accept_or_reject(la, prop, cur)
        thetas[i] = cur
    return thetas

# --- Plusieurs chaînes indépendantes ---
def run_chains(n_chains: int, theta0: np.ndarray, r: np.ndarray, y: np.ndarray, inv_cov: np.ndarray,
               n_steps: int, rel_step: float = 0.01):
    chains = []
    for _ in range(n_chains):
        theta_init = theta0 + 1e-4 * np.random.randn(theta0.size)
        chains.append(metropolis_hastings(theta_init, r, y, inv_cov, n_steps, rel_step=rel_step))
    return chains

# =========================
# Visualisation données
# =========================
plt.figure(figsize=(8,5))
plt.plot(r, y, label='Données', color='tab:blue')
plt.xscale("log")
plt.xlabel("r (kpc, log scale)")
plt.ylabel("y")
plt.title("Profil observé y(r)")
plt.grid(True, which="both", linestyle='--')
plt.legend()
plt.savefig(out /"mcmc_data_profile.png", dpi=300)
plt.show()

# =========================
# Covariance du bruit
# =========================
# Attention: M=10000 est coûteux ; tu peux réduire à 2000 pour des tests rapides
M_cov = 10000
t0_cov = time.time()
C = covar(PSD, M_cov)
invC = np.linalg.inv(C)
t1_cov = time.time()
print(f"[Covariance] Temps estimation + inversion: {t1_cov - t0_cov:.2f} s (M={M_cov})")

plt.figure(figsize=(6,5))
plt.imshow(invC, cmap="viridis", aspect="auto")
plt.colorbar(label="Valeurs de C^{-1}")
plt.title("Matrice de covariance inverse (bruit coloré)")
plt.tight_layout()
plt.savefig(out /"mcmc_inverse_covariance.png", dpi=300)
plt.show()

# =========================
# Initialisation MCMC
# =========================
# Ordre des paramètres: (rp, rho0, A, mu, sig)
theta_start = np.array([200.0, 0.1, 20.0, 1500.0, 300.0])

# Vérifier qu’on part dans le prior
if not np.isfinite(log_prior(theta_start)):
    raise ValueError("Paramètres initiaux hors des bornes du prior.")

n_steps  = 10000
n_chains = 10
rel_step = 0.01  # échelle relative des propositions

# =========================
# MCMC + Emissions
# =========================
tracker = EmissionsTracker()
tracker.start()
t0 = time.time()

chain_main = metropolis_hastings(theta_start, r, y, invC, n_steps, rel_step=rel_step)
chains = run_chains(n_chains, theta_start, r, y, invC, n_steps, rel_step=rel_step)

t1 = time.time()
tracker.stop()
em_kg = getattr(tracker, "final_emissions", 0.0)

print(f"[MCMC] Temps total: {t1 - t0:.2f} s | Émissions ~ {em_kg:.3e} kg CO2eq")
if not CODECARBON_OK:
    print("codecarbon indisponible : émissions affichées à 0 (fallback).")

# =========================
# Traces & Figures (PNG)
# =========================
# 1) Trace rho0 (chaîne principale)
plt.figure(figsize=(9,4))
plt.plot(chain_main[:, 1], lw=0.8)
plt.xlabel('Étape')
plt.ylabel('rho0')
plt.title('Trace de rho0 (chaîne principale)')
plt.tight_layout()
plt.savefig(out /"mcmc_trace_rho0_main.png", dpi=300)
plt.show()

# 2) nuage (rp, rho0) (chaîne principale)
plt.figure(figsize=(5,5))
plt.plot(chain_main[:, 0], chain_main[:, 1], '.', markersize=1, alpha=0.6)
plt.xlabel('rp')
plt.ylabel('rho0')
plt.title('Nuage (rp, rho0) — chaîne principale')
plt.tight_layout()
plt.savefig(out /"mcmc_scatter_rp_rho0_main.png", dpi=300)
plt.show()

# 3) Traces rho0 pour les multiples chaînes
plt.figure(figsize=(10,5))
for i, ch in enumerate(chains, 1):
    plt.plot(ch[:, 1], lw=0.6, label=f'Chaîne {i}')
plt.xlabel('Étape')
plt.ylabel('rho0')
plt.title('Traces rho0 (multi-chaînes)')
plt.legend(ncol=2, fontsize=8)
plt.tight_layout()
plt.savefig(out /"mcmc_traces_rho0_chains.png", dpi=300)
plt.show()

# 4) Nuages (rp, rho0) pour chaque chaîne
plt.figure(figsize=(7,6))
for i, ch in enumerate(chains, 1):
    plt.plot(ch[:, 0], ch[:, 1], '.', markersize=1, alpha=0.5, label=f'Chaîne {i}')
plt.xlabel('rp')
plt.ylabel('rho0')
plt.title('Nuages (rp, rho0) — multi-chaînes')
plt.legend(ncol=2, fontsize=8)
plt.tight_layout()
plt.savefig(out /"mcmc_scatter_rp_rho0_chains.png", dpi=300)
plt.show()
