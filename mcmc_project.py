"""
MCMC Analysis Project: Random-Walk Metropolis-Hastings
=====================================================
Focus: Proposal scale tuning, burn-in effects, and Effective Sample Size (ESS)
Target: Standard Gaussian
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pymc as pm
from pathlib import Path
import csv

# Set to True if you have a working LaTeX installation, it gives prettier figures!
USE_LATEX = True
plt.rcParams['text.usetex'] = USE_LATEX

FIGURES = Path(__file__).resolve().parent / 'figures'
RESULTS = Path(__file__).resolve().parent / 'results'
plt.rcParams["font.size"] = 12
plt.rcParams["lines.linewidth"] = 1.5
plt.rcParams["figure.dpi"] = 600

plt.rcParams['text.latex.preamble'] = r'''
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{amsfonts}
'''


# Set random seed for reproducibility
np.random.seed(69)

# 1. TARGET DISTRIBUTIONS (Log-densities)

def log_normal_unimodal(x):
    # We do not need the normalising constant.
    """Log-density of standard normal N(0, 1)"""
    return -0.5 * x**2

# 2. HELPER: EFFECTIVE SAMPLE SIZE & AUTOCORRELATION

# We hope that ck/c0 quickly -> 0 even for smaller k's how can that happen?
def compute_acf(chain, max_lag=50):
    """Compute autocorrelation function manually"""
    n = len(chain)
    mean = np.mean(chain)
    c0 = np.sum((chain - mean) ** 2) / n
    if c0 == 0:
        return np.full(min(max_lag, n), np.nan)
    acf_vals = [1.0]
    for lag in range(1, max_lag):
        c_lag = np.sum((chain[:-lag] - mean) * (chain[lag:] - mean)) / n
        # doubt 1. We are subtracting the full mean, instead of the sliced mean, is it valid? Kendall's bias
        # doubt 2. regarding whether we should divide by n (biased) or n- lag(unbiased) and why??
        acf_vals.append(c_lag / c0)
    return np.array(acf_vals)

def compute_ess(chain):
    """Effective Sample Size using integrated autocorrelation time"""
    acf = compute_acf(chain, max_lag=min(100, len(chain)//2))
    # Integrated autocorrelation time (fixed-lag truncation)
    if not np.all(np.isfinite(acf)):
        return np.nan
    tau_int = 1 + 2 * np.sum(acf[1:])  # Start from lag 1
    tau_int = max(tau_int, 1.0)  # Conservative cap: ESS <= N
    ess = len(chain) / tau_int
    return ess

def compute_mcse(chain):
    """Monte Carlo Standard Error"""
    ess_val = compute_ess(chain)
    # Bessel's correction n-1 instead of n
    variance = np.var(chain, ddof=1)
    mcse = np.sqrt(variance / ess_val)
    return mcse

# 3 EXPERIMENTS
# 3.1 EXPERIMENT 1: PROPOSAL SCALE TUNING (Unimodal Target)

def experiment_1_proposal_scale():
    """
    Vary proposal scale (sigma_prop) and measure:
    - ESS
    - Trace plot behavior
    """
    print("\n" + "="*70)
    print("EXPERIMENT 1: Proposal Scale Tuning (Unimodal Gaussian)")
    print("="*70)

    # 1 is same as the normal that we wish to sample from
    proposal_scales = [0.1, 0.5, 1, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 5]
    plot_scales = [0.1, 0.5, 1, 2.3, 5]

    # total # of draws
    n_iter = 5000

    # reject first 1000 draws
    burn_in = 1000
    
    results_exp1 = {}
    
    fig, axes = plt.subplots(len(plot_scales), 2, figsize=(14, 12))
    
    for sigma_prop in proposal_scales:
        with pm.Model() as model:
            # Define the target via potential (log probability)
            pm.Potential('target', log_normal_unimodal(pm.Flat('x')))
        
        # Use pymc sampling with Metropolis (Random-Walk MH)
        with model:
            trace = pm.sample(
                draws=n_iter,
                tune=burn_in,
                step=pm.Metropolis(S=np.array([[sigma_prop**2]]), tune=False),
                cores=1,
                random_seed=42,
                progressbar=False,
                return_inferencedata=True,
                chains = 4
            )
        
        # Extract chain (post-warmup)
        chain = trace.posterior['x'].values[0, :]  # shape: (n_iter,)
        
        # Compute diagnostics
        ess_val = compute_ess(chain)
        mcse_val = compute_mcse(chain)
        
        results_exp1[sigma_prop] = {
            'chain': chain,
            'ess': ess_val,
            'mcse': mcse_val,
            'sigma': sigma_prop
        }
        
        print(fr"$\sigma_prop$ = {sigma_prop:5.1f} | ESS = {ess_val:7.0f} | MCSE = {mcse_val:.4f}")
        
        if sigma_prop not in plot_scales:
            continue
        idx = plot_scales.index(sigma_prop)

        # Plot trace
        axes[idx, 0].plot(chain, alpha=0.7, linewidth=0.5)
        axes[idx, 0].set_ylabel(fr'$\sigma$={sigma_prop}')
        axes[idx, 0].set_title(fr'Trace ($\sigma$={sigma_prop})')
        axes[idx, 0].axhline(0, color='red', linestyle='--', alpha=0.5)
        
        # Plot histogram vs true density
        axes[idx, 1].hist(chain, bins=40, density=True, alpha=0.7, label='Empirical')
        x_grid = np.linspace(-4, 4, 200)
        axes[idx, 1].plot(x_grid, stats.norm.pdf(x_grid, 0, 1), 'r-', linewidth=2, label='True N(0,1)')
        axes[idx, 1].set_ylabel(fr'$\sigma$={sigma_prop}')
        axes[idx, 1].set_title(fr'Histogram ($\sigma$={sigma_prop})')
        axes[idx, 1].legend(fontsize=8)
    
    plt.tight_layout()
    plt.savefig(FIGURES / 'exp1_proposal_scale.png', dpi=600, bbox_inches='tight')
    print("\n✓ Saved: exp1_proposal_scale.png")
    plt.close()
    
    return results_exp1

# 3.2 EXPERIMENT 2: BURN-IN / WARMUP EFFECTS

def experiment_2_burnin():
    """
    Show impact of burn-in on:
    - Transient behavior from a fixed starting point
    - Cumulative mean bias
    - ESS efficiency post-burn-in
    """
    print("\n" + "="*70)
    print("EXPERIMENT 2: Burn-in / Warmup Effects (Unimodal Gaussian)")
    print("="*70)
    
    n_iter = 10000
    burn_in_values = [0, 500, 2000, 19]  # Different burn-in lengths
    sigma_prop = 2.3

    # extreme starting value
    start_dict = {'x': 21.0}
    
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()
    
    results_exp2 = {}
    
    for idx, burn_in in enumerate(burn_in_values):
        with pm.Model() as model:
            pm.Potential('target', log_normal_unimodal(pm.Flat('x')))
        
        with model:
            trace = pm.sample(
                draws=n_iter,
                tune=burn_in,
                step=pm.Metropolis(S=np.array([[sigma_prop**2]]), tune=False),
                cores=1,
                random_seed=42,
                progressbar=False,
                return_inferencedata=True,
                initvals=start_dict,
                chains = 4
            )
        
        chain = trace.posterior['x'].values[0, :]
        
        # Compute cumulative mean
        cumulative_mean = np.cumsum(chain) / np.arange(1, len(chain) + 1)
        
        # ESS after burn-in
        ess_val = compute_ess(chain)
        
        results_exp2[burn_in] = {'chain': chain, 'ess': ess_val, 'mcse': compute_mcse(chain)}
        
        # Plot cumulative mean
        axes[idx].plot(cumulative_mean, linewidth=1.5, label=f'Cumulative mean')
        axes[idx].axhline(0, color='red', linestyle='--', alpha=0.5, label='True mean = 0')
        axes[idx].set_xlabel(r'Iteration $\rightarrow$')
        axes[idx].set_ylabel(r'Cumulative Mean $\rightarrow$')
        axes[idx].set_title(f'Burn-in = {burn_in}, ESS = {ess_val:.0f}')
        axes[idx].legend(fontsize=9)
        axes[idx].grid(alpha=0.3)
        
        print(f"Burn-in = {burn_in:4d}, ESS = {ess_val:7.0f}")
    
    plt.tight_layout()
    plt.savefig(FIGURES / 'exp2_burnin.png', dpi=600, bbox_inches='tight')
    print("\n✓ Saved: exp2_burnin.png")
    plt.close()
    
    return results_exp2


# 3.3 EXPERIMENT 3: ESS & AUTOCORRELATION (Full vs Thinned)

def experiment_3_ess_acf():
    """
    Compare full chain vs thinned chain:
    - Autocorrelation plots
    - ESS comparison
    - MCSE comparison
    """
    print("\n" + "="*70)
    print("EXPERIMENT 3: ESS, ACF & Thinning (Unimodal Gaussian)")
    print("="*70)
    
    n_iter = 8000
    proposal_scales = [0.5, 1, 2.3, 4]
    thin_factors = [1, 5, 10, 20]

    # extreme starting value
    start_dict = {'x': 21.0}
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    results_exp3 = {}

    for sigma_prop in proposal_scales:
        burn_in = int(np.ceil(2 * start_dict['x'] / sigma_prop))
        # Run MCMC
        with pm.Model() as model:
            pm.Potential('target', log_normal_unimodal(pm.Flat('x')))
    
        with model:
            trace = pm.sample(
                draws=n_iter,
                tune=burn_in,
                step=pm.Metropolis(S=np.array([[sigma_prop**2]]), tune=False),
                cores=1,
                random_seed=42,
                progressbar=False,
                return_inferencedata=True,
                chains=4,
                initvals=start_dict
            )
    
        chain_full = trace.posterior['x'].values[0, :]
    
        for idx, thin in enumerate(thin_factors):
            chain_thinned = chain_full[::thin]  # Every thin-th sample
        
            # Compute diagnostics
            ess_thin = compute_ess(chain_thinned)
            mcse_thin = compute_mcse(chain_thinned)
        
            results_exp3[(sigma_prop, thin)] = {
                'chain': chain_thinned,
                'ess': ess_thin,
                'mcse': mcse_thin,
                'n_samples': len(chain_thinned),
                'burn_in': burn_in
            }
        
            print(f"Scale={sigma_prop} | Thin k={thin:2d} | n_samples={len(chain_thinned):5d} | ESS={ess_thin:7.0f} | MCSE={mcse_thin:.4f}")
            if sigma_prop != 4:
                continue

            # ACF
            acf = compute_acf(chain_thinned, max_lag=50)
        
            ax_row = idx // 2
            ax_col = idx % 2
            ax = axes[ax_row, ax_col]
        
            ax.stem(range(len(acf)), acf, basefmt=' ')
            ax.axhline(0, color='black', linewidth=0.8)
            ax.axhline(0.05, color='red', linestyle='--', alpha=0.5, label=r'$\pm 0.05$ Threshold')
            ax.axhline(-0.05, color='red', linestyle='--', alpha=0.5)
            ax.set_xlabel(r'Lag $\rightarrow$')
            ax.set_ylabel(r'ACF $\rightarrow$')
            ax.legend(fontsize=9)
            ax.set_title(f'k (thinning) = {thin}, n = {len(chain_thinned)}, ESS = {ess_thin:.0f}, MCSE = {mcse_thin:.4f}')


    
        # Add comparison text
        ess_full = compute_ess(chain_full)
        mcse_full = compute_mcse(chain_full)
        print(f"\nFull chain: n={len(chain_full)}, ESS={ess_full:.0f}, MCSE={mcse_full:.4f}")
    
    plt.tight_layout()
    plt.savefig(FIGURES / 'exp3_acf_ess.png', dpi=600, bbox_inches='tight')
    print("\n✓ Saved: exp3_acf_ess.png")
    plt.close()
    
    return results_exp3

# 4. RUN ALL EXPERIMENTS

if __name__ == "__main__":
    print("\n" + "="*70)
    print("MCMC PROJECT: RANDOM-WALK METROPOLIS-HASTINGS ANALYSIS")
    print("="*70)
    
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    # Run experiments (diagnostics use the first of four chains, as originally).
    exp1 = experiment_1_proposal_scale()
    exp2 = experiment_2_burnin()
    exp3 = experiment_3_ess_acf()

    # Save numerical results for the report (without the raw chains).
    tables = [
        ('exp1_proposal_scale.csv', ['proposal_scale', 'ess', 'mcse'],
         [(scale, r['ess'], r['mcse']) for scale, r in exp1.items()]),
        ('exp2_burnin.csv', ['burn_in', 'ess', 'mcse'],
         [(burn, r['ess'], r['mcse']) for burn, r in exp2.items()]),
        ('exp3_acf_ess.csv', ['proposal_scale', 'burn_in', 'thinning', 'n_samples', 'ess', 'mcse'],
         [(scale, r['burn_in'], thin, r['n_samples'], r['ess'], r['mcse'])
          for (scale, thin), r in exp3.items()]),
    ]
    for filename, header, rows in tables:
        with (RESULTS / filename).open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
    
    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETE")
    print("="*70)
    print("\nGenerated plots:")
    print("  1. exp1_proposal_scale.png")
    print("  2. exp2_burnin.png")
    print("  3. exp3_acf_ess.png")
    print("\nNumerical results saved in results/.")
