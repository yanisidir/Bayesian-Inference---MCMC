#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import emcee
from emcee.autocorr import function_1d
from getdist import MCSamples, plots
from scipy.optimize import curve_fit
from scipy.stats import norm
from pathlib import Path

out = Path("figures"); out.mkdir(exist_ok=True)

# ====== Données ======
df = pd.read_csv('data/f1245_888.dat', sep=',', header=0)
x = df['L'].to_numpy()
y = df['f'].to_numpy()

mask_bruit = x > 6600
mask_fit   = x > 6350
x_bruit, y_bruit = x[mask_bruit], y[mask_bruit]
x_fit,   y_fit   = x[mask_fit],   y[mask_fit]

# ====== Modèles ======
def cont(x, a, b): return a*x + b

def doublet_F_sigma_mu(x, F, sigma, mu, a, b):
    mu1 = (4959.0/5007.0) * mu
    mu2 = mu
    A1 = (F/4.0) / (np.sqrt(2*np.pi)*sigma)
    A2 = (3*F/4.0) / (np.sqrt(2*np.pi)*sigma)
    g1 = A1 * np.exp(-0.5*((x - mu1)/sigma)**2)
    g2 = A2 * np.exp(-0.5*((x - mu2)/sigma)**2)
    return g1 + g2 + cont(x, a, b)

# ====== Bruit & continuum (zone >6600Å) ======
def fit_continuum(x, y):
    p, _ = curve_fit(cont, x, y)
    a0, b0 = p
    resid = y - cont(x, a0, b0)
    sigma = np.std(resid)
    return a0, b0, sigma

a_lin, b_lin, sigma_noise = fit_continuum(x_bruit, y_bruit)
print(f"[Continuum] a = {a_lin:.3e}, b = {b_lin:.3e}, sigma_bruit = {sigma_noise:.3e}")

# ====== Priors ======
mu_guess = x_fit[np.argmax(y_fit)]

F_guess = np.trapezoid(np.clip(y_fit - cont(x_fit, a_lin, b_lin), 0, None), x_fit)

F_min, F_max = 0.0, max(1e-12, 5*F_guess + 1e-12)
logsig_min, logsig_max = np.log(0.5), np.log(20.0)
mu_min, mu_max = mu_guess - 80.0, mu_guess + 80.0
a_min, a_max = a_lin - 5e-17, a_lin + 5e-17
b_min, b_max = b_lin - 5e-14, b_lin + 5e-14

prior_lo = np.array([F_min, logsig_min, mu_min, a_min, b_min])
prior_hi = np.array([F_max, logsig_max, mu_max, a_max, b_max])

def log_prior(theta):
    return 0.0 if np.all((theta >= prior_lo) & (theta <= prior_hi)) else -np.inf

def log_likelihood(theta, x, y, sigma_noise):
    F, logsig, mu, a, b = theta
    sigma = np.exp(logsig)
    m = doublet_F_sigma_mu(x, F, sigma, mu, a, b)
    resid = (y - m) / sigma_noise
    return -0.5*np.sum(resid**2)

def log_prob(theta, x, y, sigma_noise):
    lp = log_prior(theta)
    if not np.isfinite(lp): return -np.inf
    return lp + log_likelihood(theta, x, y, sigma_noise)

# ====== Sanity check visuel ======
guess = np.array([max(F_guess, 1e-12), np.log(5.0), mu_guess, a_lin, b_lin])
plt.figure(figsize=(10,5))
plt.plot(x_fit, y_fit, lw=0.8, label='Données (>6350Å)')
plt.plot(x_fit, doublet_F_sigma_mu(x_fit, guess[0], np.exp(guess[1]), guess[2], guess[3], guess[4]),
         lw=1.5, label='Modèle (guess)')
plt.xlabel('λ (Å)'); plt.ylabel('Flux'); plt.legend(); plt.tight_layout()
plt.savefig(out/'oiii_guess.png', dpi=300); plt.show()

# ====== MCMC : K ensembles indépendants ======
n_dim, n_walkers = 5, 48
n_steps = 8000
burn = int(0.2*n_steps)

rng_global = np.random.default_rng(0)
width = (prior_hi - prior_lo)*np.array([0.1, 0.05, 0.05, 0.25, 0.25])

moves = [emcee.moves.StretchMove(a=2.0),
         emcee.moves.DEMove(),
         emcee.moves.DESnookerMove()]

def run_one(seed):
    rng = np.random.default_rng(seed)
    p0 = guess + rng.normal(0, width, size=(n_walkers, n_dim))
    p0 = np.clip(p0, prior_lo, prior_hi)
    smp = emcee.EnsembleSampler(n_walkers, n_dim, log_prob, args=(x_fit, y_fit, sigma_noise), moves=moves)
    smp.run_mcmc(p0, n_steps, progress=True)
    return smp

K = 3  # nombre d'ensembles
samplers = [run_one(100+i) for i in range(K)]

# ====== R-hat entre ensembles ======
def flatten_after_burn(s):
    c = s.get_chain(discard=burn)  # (N,W,D)
    return c.reshape(-1, n_dim)    # (N*W, D)

chains_list = [flatten_after_burn(s) for s in samplers]
Nmin = min(ch.shape[0] for ch in chains_list)       # égalise les longueurs
arr = np.stack([ch[:Nmin, :] for ch in chains_list], axis=0)  # (M=K, N, D)

def rhat_MND(arr):
    M, N, D = arr.shape
    means = arr.mean(axis=1)                 # (M,D)
    mean_tot = means.mean(axis=0)            # (D,)
    B = (N/(M-1)) * np.sum((means - mean_tot)**2, axis=0)
    W = np.mean(np.var(arr, axis=1, ddof=1), axis=0)
    Vhat = ((N-1)/N)*W + (B/N)               # estimateur classique
    return np.sqrt(Vhat / W)

R = rhat_MND(arr)
print("R̂ (entre ensembles):", R, "→", "OK" if np.all(R<1.03) else "à prolonger")

# prolonge chaque ensemble de 4000 pas
extra = 4000
for s in samplers:
    s.run_mcmc(s.get_last_sample(), extra, progress=True)

# puis recalcule arr et R-hat
chains_list = [flatten_after_burn(s) for s in samplers]
Nmin = min(ch.shape[0] for ch in chains_list)
arr = np.stack([ch[:Nmin, :] for ch in chains_list], axis=0)
print("R̂ (entre ensembles) après top-up:", rhat_MND(arr))

# ====== Autocorr & ESS (sur le 1er ensemble pour info) ======
try:
    tau = samplers[0].get_autocorr_time(tol=0)
    ess = (n_walkers*(n_steps-burn))/(2*tau)
    print("tau (ensemble #1):", tau)
    print("ESS (ensemble #1):", ess)
except Exception as e:
    print("Autocorr non fiable:", e)

# ====== Regroupement des samples pour l’inférence finale ======
S_concat = np.concatenate(chains_list, axis=0)  # (K*Nmin, D) en (F, logsig, mu, a, b)
F_s, logsig_s, mu_s, a_s, b_s = S_concat.T
sigma_s = np.exp(logsig_s)
z_s = mu_s/5007.0 - 1.0
samples_phys = np.vstack([F_s, sigma_s, z_s, a_s, b_s]).T
names = ['F','sigma','z','a','b']

q16,q50,q84 = np.percentile(samples_phys, [16,50,84], axis=0)
print("\nParamètres (médiane [16–84%])")
for n,lo,md,hi in zip(names, q16, q50, q84):
    print(f"{n:>6s} = {md:.6g}  [{lo:.6g}, {hi:.6g}]")
print(f"\nRedshift: z = {q50[2]:.6f} ± {(q84[2]-q16[2])/2:.6f}")

# ====== Tracé final ======
plt.figure(figsize=(10,5))
plt.plot(x_fit, y_fit, lw=0.8, label='Données (>6350Å)')
plt.plot(x_fit, doublet_F_sigma_mu(x_fit, q50[0], q50[1], 5007*(1+q50[2]), q50[3], q50[4]),
         lw=2, label='Modèle (médiane)')
plt.xlabel('λ (Å)'); plt.ylabel('Flux'); plt.legend(); plt.tight_layout()
plt.savefig(out/'oiii_fit_final.png', dpi=300); plt.show()

# ====== Triangle (GetDist) ======
# (Pour réduire les warnings de lissage, on peut sous-échantillonner pour l'affichage)
plot_samples = samples_phys[::10]  # seulement 10% pour GetDist
mcs = MCSamples(samples=plot_samples, names=names, labels=names, label='emcee (multi-ensembles)')
g = plots.get_subplot_plotter()
if hasattr(g.settings, "set_with_subplot_size"): g.settings.set_with_subplot_size(2)
if hasattr(g.settings, "smooth_scale_2D"):       g.settings.smooth_scale_2D = 0.5
g.triangle_plot(mcs, names, filled=True, contour_colors=['tab:blue'])
plt.suptitle('Posterior — [OIII] (F, sigma, z, a, b)', y=0.92)
plt.savefig(out/'oiii_triangle.png', dpi=300, bbox_inches='tight'); plt.show()

