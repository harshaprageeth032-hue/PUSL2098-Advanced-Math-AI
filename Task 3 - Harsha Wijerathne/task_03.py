import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import logsumexp

# 1. Reproducible random number generator (modern NumPy API)
rng = np.random.default_rng(42)

# 2. Vectorised synthetic data generation (N = 500)
N = 500
true_weights = np.array([0.35, 0.65])
true_means = np.array([-2.0, 3.0])
true_stds = np.array([0.8, 1.5])

components = rng.choice([0, 1], size=N, p=true_weights)
X = rng.normal(loc=true_means[components], scale=true_stds[components])
empirical_w1 = np.mean(components == 0)

# 3. Parameter initialisation
pi = np.array([0.5, 0.5])
mu = np.array([np.min(X) + 1.0, np.max(X) - 1.0])
var = np.array([np.var(X), np.var(X)])
var_floor = 1e-6  # Prevents variance collapse / singularity (sigma_k^2 -> 0)

def compute_log_likelihood_and_resp(X, pi, mu, var):
    """Computes exact observed log-likelihood and responsibilities in log-space."""
    log_weighted_prob = np.log(pi) + norm.logpdf(X[:, None], loc=mu, scale=np.sqrt(var))
    log_marginal = logsumexp(log_weighted_prob, axis=1, keepdims=True)
    log_likelihood = np.sum(log_marginal)
    gamma = np.exp(log_weighted_prob - log_marginal)
    return log_likelihood, gamma

# 4. Run EM Algorithm
max_iters = 100
tol = 1e-6
ll_init, _ = compute_log_likelihood_and_resp(X, pi, mu, var)
log_likelihoods = [ll_init]

for iteration in range(1, max_iters + 1):
    # E-step (in log-space)
    _, gamma = compute_log_likelihood_and_resp(X, pi, mu, var)
    
    # M-step
    N_k = np.sum(gamma, axis=0)
    pi = N_k / N
    mu = np.sum(gamma * X[:, None], axis=0) / N_k
    var = np.sum(gamma * (X[:, None] - mu)**2, axis=0) / N_k
    var = np.maximum(var, var_floor)  # Enforce variance floor
    
    # Evaluate exact log-likelihood
    ll, _ = compute_log_likelihood_and_resp(X, pi, mu, var)
    log_likelihoods.append(ll)
    
    # Check convergence
    if abs(ll - log_likelihoods[-2]) < tol:
        print(f"Status: Converged at iteration {iteration} (tol = {tol})")
        break
else:
    print(f"Warning: Reached maximum iterations ({max_iters}) without converging.")

# Sort components by mean for consistent comparison with true parameters
order = np.argsort(mu)
pi, mu, var = pi[order], mu[order], var[order]
stds = np.sqrt(var)

# 5. Terminal Output Summary (Cleanly aligned for Appendix Screenshot)
ll_diffs = np.diff(log_likelihoods)
mono_tol = 1e-12
is_monotonic = np.all(ll_diffs >= -mono_tol)

print("=" * 64)
print(f"Empirical sample proportion (Comp 1): {empirical_w1:.4f} (True: {true_weights[0]:.2f})")
print(f"Initial Log-Likelihood              : {log_likelihoods[0]:.4f}")
print(f"Final Log-Likelihood                : {log_likelihoods[-1]:.4f}")
print(f"Min step increment (Δℓ)             : {np.min(ll_diffs):.4e}")
print(f"Strictly Non-Decreasing (tol=1e-12) : {is_monotonic}")
print("=" * 64)
print(f"{'Parameter':<12} | {'Comp 1 Est':>10} | {'Comp 1 True':>11} | {'Comp 2 Est':>10} | {'Comp 2 True':>11}")
print("-" * 64)
print(f"{'Weight (π)':<12} | {pi[0]:>10.4f} | {true_weights[0]:>11.4f} | {pi[1]:>10.4f} | {true_weights[1]:>11.4f}")
print(f"{'Mean (μ)':<12} | {mu[0]:>10.4f} | {true_means[0]:>11.4f} | {mu[1]:>10.4f} | {true_means[1]:>11.4f}")
print(f"{'Std Dev (σ)':<12} | {stds[0]:>10.4f} | {true_stds[0]:>11.4f} | {stds[1]:>10.4f} | {true_stds[1]:>11.4f}")
print("=" * 64)

# 6. Plot 1: True vs. Fitted Density on Synthetic Histogram (Fixed Legend Placement)
x_grid = np.linspace(np.min(X) - 1, np.max(X) + 1, 600)
true_pdf = (true_weights[0] * norm.pdf(x_grid, true_means[0], true_stds[0]) +
            true_weights[1] * norm.pdf(x_grid, true_means[1], true_stds[1]))

comp1_pdf = pi[0] * norm.pdf(x_grid, mu[0], stds[0])
comp2_pdf = pi[1] * norm.pdf(x_grid, mu[1], stds[1])
fitted_pdf = comp1_pdf + comp2_pdf

plt.figure(figsize=(8.5, 5.0))
plt.hist(X, bins=30, density=True, alpha=0.35, color='steelblue', edgecolor='black', label='Synthetic Data Histogram (N=500)')
plt.plot(x_grid, true_pdf, 'k--', linewidth=2.2, label='True Mixture Density')
plt.plot(x_grid, fitted_pdf, color='darkorange', linewidth=2.2, label='EM Fitted Mixture Density')
plt.plot(x_grid, comp1_pdf, 'b:', linewidth=1.6, label=f'Fitted Comp 1 ($\\hat{{\\pi}}_1={pi[0]:.3f}, \\hat{{\\mu}}_1={mu[0]:.2f}$)')
plt.plot(x_grid, comp2_pdf, 'r:', linewidth=1.6, label=f'Fitted Comp 2 ($\\hat{{\\pi}}_2={pi[1]:.3f}, \\hat{{\\mu}}_2={mu[1]:.2f}$)')

plt.ylim(0, 0.28)
plt.title('1-D Two-Component GMM: True vs. EM Fitted Density (Seed = 42)')
plt.xlabel('x')
plt.ylabel('Probability Density')
plt.legend(loc='upper right', frameon=True, fontsize=8.5)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('gmm_fitted_density.png', dpi=300)
plt.show()

# 7. Plot 2: Log-Likelihood & Log-Scale Increment (Δℓ) per Iteration
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

iters = np.arange(len(log_likelihoods))
ax1.plot(iters, log_likelihoods, 'o-', color='darkgreen', linewidth=2, markersize=4)
ax1.set_title('Observed Log-Likelihood $\\ell(\\theta^{(t)})$')
ax1.set_xlabel('Iteration (t)')
ax1.set_ylabel('Log-Likelihood $\\ell(\\theta)$')
ax1.grid(alpha=0.3)

ax2.semilogy(np.arange(1, len(log_likelihoods)), np.maximum(ll_diffs, 1e-16), 's-', color='purple', linewidth=2, markersize=4)
ax2.axhline(tol, color='red', linestyle='--', linewidth=1.2, label=f'Convergence Tol ($10^{{-6}}$)')
ax2.set_title('Log-Likelihood Increment $\\Delta\\ell$ (Log Scale)')
ax2.set_xlabel('Iteration (t)')
ax2.set_ylabel('$\\ell(\\theta^{(t)}) - \\ell(\\theta^{(t-1)})$')
ax2.legend()
ax2.grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('gmm_log_likelihood.png', dpi=300)
plt.show()
