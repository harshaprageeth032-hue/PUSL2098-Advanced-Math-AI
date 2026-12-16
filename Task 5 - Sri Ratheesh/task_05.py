import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

# ==============================================================================
# PART 5.1(a): Catastrophic Cancellation in f(x) = (1 - cos(x)) / x^2
# ==============================================================================
def f_naive(x):
    return (1.0 - np.cos(x)) / (x ** 2)

def f_stable(x):
    # Half-angle identity: 1 - cos(x) = 2 * sin^2(x/2)
    half_x = 0.5 * x
    return 0.5 * (np.sin(half_x) / half_x) ** 2

x_test = 1e-8
val_naive = f_naive(x_test)
val_stable = f_stable(x_test)
# High-accuracy reference via Taylor series: 1/2 - x^2/24 + x^4/720
val_exact = 0.5 - (x_test ** 2) / 24.0 + (x_test ** 4) / 720.0
rel_err_naive = abs(val_naive - val_exact) / abs(val_exact)
rel_err_stable = abs(val_stable - val_exact) / abs(val_exact)

# ==============================================================================
# PART 5.1(b): Naive Softmax Overflow vs. Log-Sum-Exp Shift
# ==============================================================================
def softmax_naive(z):
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)

def softmax_stable(z):
    c = np.max(z)
    shifted = z - c
    log_sum_exp = c + np.log(np.sum(np.exp(shifted)))
    return np.exp(z - log_sum_exp)

z_small = np.array([1.0, 2.0, 3.0])
z_large = np.array([1000.0, 1001.0, 1002.0])

with np.errstate(over='ignore', invalid='ignore'):
    sm_naive_small = softmax_naive(z_small)
    sm_stable_small = softmax_stable(z_small)
    sm_naive_large = softmax_naive(z_large)
    sm_stable_large = softmax_stable(z_large)

# ==============================================================================
# PART 5.2: Composite Trapezoidal Rule & Richardson Extrapolation (Romberg)
# ==============================================================================
def integrand(x):
    return np.exp(-x ** 2)

def composite_trapezoidal(f, a, b, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])

a, b = 0.0, 1.0
I_ref = (np.sqrt(np.pi) / 2.0) * erf(1.0)

T_n4 = composite_trapezoidal(integrand, a, b, 4)
T_n8 = composite_trapezoidal(integrand, a, b, 8)
R_11 = (4.0 * T_n8 - T_n4) / 3.0  # One step of Richardson extrapolation

err_n4 = abs(I_ref - T_n4)
err_n8 = abs(I_ref - T_n8)
err_romberg = abs(I_ref - R_11)
obs_order = np.log2(err_n4 / err_n8)

# ==============================================================================
# TERMINAL OUTPUT SUMMARY (Cleanly formatted for IDLE Shell screenshot)
# ==============================================================================
print("=" * 72)
print("TASK 5: NUMERICAL METHODS & STABILITY - EXECUTION SUMMARY")
print("=" * 72)
print("[5.1a] Catastrophic Cancellation at x = 1.0e-08 (IEEE 754 float64)")
print(f"  Reference Value (Taylor)     : {val_exact:.16f}")
print(f"  Naive Formula (1-cos x)/x^2  : {val_naive:.16f}  (Rel Err: {rel_err_naive:.2e})")
print(f"  Stable Half-Angle Formula    : {val_stable:.16f}  (Rel Err: {rel_err_stable:.2e})")
print("-" * 72)
print("[5.1b] Softmax Overflow & Log-Sum-Exp Stabilisation")
print(f"  Small input z = {z_small.tolist()}")
print(f"    Naive Softmax              : {np.round(sm_naive_small, 6).tolist()}")
print(f"    Stable Log-Sum-Exp Softmax : {np.round(sm_stable_small, 6).tolist()}")
print(f"  Large input z = {z_large.tolist()}")
print(f"    Naive Softmax              : {sm_naive_large.tolist()}")
print(f"    Stable Log-Sum-Exp Softmax : {np.round(sm_stable_large, 6).tolist()}")
print("-" * 72)
print("[5.2] Composite Trapezoidal Rule & Richardson Extrapolation on [0, 1]")
print(f"  Exact Reference (sqrt(pi)/2 * erf(1)) : {I_ref:.15f}")
print("-" * 72)
print(f"{'Method':<26} | {'Estimate':<18} | {'Absolute Error':<14}")
print("-" * 72)
print(f"{'Trapezoidal (n = 4)':<26} | {T_n4:<18.15f} | {err_n4:<14.6e}")
print(f"{'Trapezoidal (n = 8)':<26} | {T_n8:<18.15f} | {err_n8:<14.6e}")
print(f"{'Richardson / Romberg R1,1':<26} | {R_11:<18.15f} | {err_romberg:<14.6e}")
print("-" * 72)
print(f"  Observed Order of Convergence (n=4 -> n=8) : {obs_order:.4f} (Theoretical: 2.0)")
print(f"  Error Reduction Factor (T_8 -> Romberg)    : {err_n8 / err_romberg:.1f}x")
print("=" * 72)

# ==============================================================================
# FIGURE 5.1: Catastrophic Cancellation Error & Softmax Stability
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

x_vals = np.logspace(-10, -1, 300)
exact_vals = 0.5 - (x_vals ** 2) / 24.0 + (x_vals ** 4) / 720.0
err_naive_curve = np.abs(f_naive(x_vals) - exact_vals) / np.abs(exact_vals)
err_stable_curve = np.abs(f_stable(x_vals) - exact_vals) / np.abs(exact_vals)

ax1.loglog(x_vals, np.maximum(err_naive_curve, 1e-17), color='crimson', linewidth=1.8,
           label='Naive: $(1 - \\cos x)/x^2$')
ax1.loglog(x_vals, np.maximum(err_stable_curve, 1e-17), color='navy', linewidth=1.8,
           label='Stable: $2\\sin^2(x/2)/x^2$')
ax1.axvline(1e-8, color='black', linestyle='--', linewidth=1.1, label='$x = 10^{-8}$')
ax1.set_title('Relative Error of $f(x) = (1 - \\cos x)/x^2$ (float64)')
ax1.set_xlabel('Input $x$ (log scale)')
ax1.set_ylabel('Relative Error (log scale)')
ax1.grid(True, which='both', alpha=0.3)
ax1.legend(fontsize=8.5)

labels = ['$z_1=1000$', '$z_2=1001$', '$z_3=1002$']
x_pos = np.arange(len(labels))
bars = ax2.bar(x_pos, sm_stable_large, width=0.5, color=['#3b7ea1', '#2ca02c', '#ff7f0e'],
               edgecolor='black')
for bar, val in zip(bars, sm_stable_large):
    ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, f'{val:.4f}',
             ha='center', va='bottom', fontsize=9)
ax2.set_ylim(0, 0.78)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(labels)
ax2.set_title('Stabilised Softmax Output for $z = [1000, 1001, 1002]$')
ax2.set_ylabel('Probability $\\mathrm{softmax}(z)_i$')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('fig5_1_stability.png', dpi=300)
plt.show()

# ==============================================================================
# FIGURE 5.2: Composite Trapezoidal Rule & Convergence Comparison
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

x_fine = np.linspace(0, 1, 300)
ax1.plot(x_fine, integrand(x_fine), 'k-', linewidth=2.0, label='$f(x) = e^{-x^2}$')
x_nodes = np.linspace(0, 1, 5)  # n = 4
y_nodes = integrand(x_nodes)
for i in range(4):
    ax1.fill([x_nodes[i], x_nodes[i], x_nodes[i+1], x_nodes[i+1]],
             [0, y_nodes[i], y_nodes[i+1], 0],
             color='steelblue', alpha=0.28, edgecolor='navy', linewidth=1.2)
ax1.plot(x_nodes, y_nodes, 'bo', markersize=5, label='Trapezoidal Nodes ($n=4$)')
ax1.set_title('Composite Trapezoidal Approximation ($n = 4$)')
ax1.set_xlabel('$x$')
ax1.set_ylabel('$f(x)$')
ax1.set_ylim(0, 1.1)
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=8.5)

n_list = np.array([4, 8, 16, 32, 64])
h_list = 1.0 / n_list
trap_errs = [abs(I_ref - composite_trapezoidal(integrand, 0.0, 1.0, n)) for n in n_list]
romberg_errs = []
for n in n_list:
    t1 = composite_trapezoidal(integrand, 0.0, 1.0, n)
    t2 = composite_trapezoidal(integrand, 0.0, 1.0, 2 * n)
    romberg_errs.append(abs(I_ref - (4.0 * t2 - t1) / 3.0))

ax2.loglog(h_list, trap_errs, 'o-', color='darkorange', linewidth=2, label='Trapezoidal Error $O(h^2)$')
ax2.loglog(h_list, romberg_errs, 's-', color='darkgreen', linewidth=2, label='Romberg $R_{1,1}$ Error $O(h^4)$')
ax2.set_title('Quadrature Absolute Error vs. Step Size $h$')
ax2.set_xlabel('Step size $h$ (log scale)')
ax2.set_ylabel('Absolute Error (log scale)')
ax2.grid(True, which='both', alpha=0.3)
ax2.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig('fig5_2_quadrature.png', dpi=300)
plt.show()
