#!/usr/bin/env python
# coding: utf-8

import numpy as np
from numpy import load
from scipy.stats import norm 
from scipy.optimize import curve_fit
from getdist import MCSamples, plots
import matplotlib.pyplot as plt

from pathlib import Path

out = Path("figures")
out.mkdir(exist_ok=True)

# ======================
# Fonctions utilitaires
# ======================

# Génération de bruit coloré à partir d'une PSD
def generate_bruit_colore(psd):
    """ Génère un bruit coloré en appliquant un filtre spectral au bruit blanc. """
    b_blanc = np.random.normal(0, std, len(psd))  
    fft_b_blanc = np.fft.fft(b_blanc)  
    b_colore = np.fft.ifft(fft_b_blanc * np.sqrt(psd))  
    return np.double(np.real(b_colore))  

# Matrice de covariance du bruit
def covar(psd, M):
    """ Calcule la matrice de covariance par moyenne de M réalisations de bruit coloré. """
    N = len(psd)
    cova = np.zeros((N, N))  
    for _ in range(M):
        b_colore = generate_bruit_colore(psd)  
        cova += np.outer(b_colore, b_colore)  
    return cova / M  

# Modèle densité NFW + gaussienne
def modele(r, rp, rho0, A, mu, sig):
    """ Profil NFW généralisé + gaussienne. """
    a, b, c = 1.1, 5.5, 0.31  
    rho = rho0 / ((r / rp) ** c * (1 + (r / rp) ** a) ** ((b - c) / a))  
    glx = rho + A * norm.pdf(r, mu, sig)  
    return glx  

# ======================
# Chargement des données
# ======================
data = load('data/mydata.npz')  

PSD = data["psd"]  
y = data["y"]  
f = data["f"]  
r = data["r"]  
std = 10**(-3)  

# ======================
# Visualisation données
# ======================
plt.figure(figsize=(8,5))
plt.plot(r, y, label='Données', color='tab:blue') 
plt.xscale("log")
plt.xlabel("r (kpc, log scale)")  
plt.ylabel("Densité mesurée y") 
plt.title("Profil de densité observé en fonction du rayon")  
plt.grid(True, which="both", linestyle='--')  
plt.legend() 
plt.savefig(out /"data_profile.png", dpi=300)
plt.show()

# ======================
# Covariance bruit
# ======================
bruit = generate_bruit_colore(PSD)  
covariance = covar(PSD, 2000)   # 2000 réalisations pour être plus rapide
inv_covariance = np.linalg.inv(covariance)  

plt.figure(figsize=(6,6))
plt.imshow(inv_covariance, cmap="viridis", aspect="auto")  
plt.colorbar(label="Valeurs de la matrice inverse")
plt.title("Matrice de covariance inverse (bruit coloré)")
plt.savefig(out /"inverse_covariance.png", dpi=300)
plt.show()

# ======================
# Ajustement du modèle
# ======================
parametres_initiaux = {'rp': 200, 'rho0': 0.1, 'A': 20, 'mu': 1500, 'sig': 300}  
p0 = list(parametres_initiaux.values())  

GLX = modele(r, *p0)  

# Ajustement par minimisation du χ² (via curve_fit)
params, covs = curve_fit(modele, r, y, p0, sigma=np.sqrt(np.diag(covariance)), absolute_sigma=True)  

GLX_fit = modele(r, *params)  

plt.figure(figsize=(8,5))
plt.plot(r, y, 'o', label='Données observées', markersize=3)  
plt.plot(r, GLX_fit, '-', lw=2, label='Modèle ajusté')  
plt.xscale("log")  
plt.xlabel("r (kpc, log scale)")
plt.ylabel("Densité")
plt.title("Ajustement du modèle aux données (Maximum de vraisemblance)")
plt.legend()  
plt.savefig(out /"fit_vs_data.png", dpi=300)
plt.show()

# ======================
# Calcul du χ²
# ======================
resid = y - GLX_fit
chi2 = resid.T @ inv_covariance @ resid
ddl = len(y) - len(params)
print(f"χ² = {chi2:.2f} pour {ddl} degrés de liberté")
print(f"Valeur attendue ~ {ddl:.2f} ± {np.sqrt(2*ddl):.2f}")

# ======================
# Échantillons aléatoires
# ======================
resultats = np.random.multivariate_normal(params, covs, 1000)  

samples = MCSamples(samples=resultats, names=["rp", "rho0", "A", "mu", "sig"])  

g = plots.get_subplot_plotter()  
g.triangle_plot(samples, filled=True)  
plt.savefig(out /"triangle_plot.png", dpi=300)
plt.show()
