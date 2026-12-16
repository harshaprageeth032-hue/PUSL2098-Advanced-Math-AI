"""PUSL2098 Task 2: Calculus & Optimization  (task_02.py)
Run: python task_02.py   (needs numpy, scipy, matplotlib, pillow)
All random numbers use numpy.random.default_rng(42) so results are reproducible."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

BLUE, ORANGE, AQUA, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#666666"
plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.edgecolor": GREY,
})
lines = []
P = lines.append


# ============================================== Part 2.1
def sigmoid(z):  # overflow-safe sigmoid
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def nll(w, X, y):  # J(w) = sum[log(1+e^z) - y z] (stable)
    z = X @ w
    return np.sum(np.logaddexp(0.0, z) - y * z)


def grad_J(w, X, y):  # X^T (p - y)
    return X.T @ (sigmoid(X @ w) - y)


def hess_J(w, X):  # X^T S X,  S = diag(p(1-p))
    p = sigmoid(X @ w)
    s = p * (1 - p)
    return X.T @ (X * s[:, None]), s


rng = np.random.default_rng(42)
N, d = 200, 3
X = rng.normal(size=(N, d))
w_true = np.array([1.5, -2.0, 1.0])
y = (rng.random(N) < sigmoid(X @ w_true)).astype(float)
w0 = rng.normal(size=d)  # test point for the derivative checks

eps = 1e-6
g_fd = np.array([(nll(w0 + eps * e, X, y) - nll(w0 - eps * e, X, y)) / (2 * eps) for e in np.eye(d)])
grad_err = np.max(np.abs(grad_J(w0, X, y) - g_fd))
H, s = hess_J(w0, X)
H_fd = np.array([(grad_J(w0 + eps * e, X, y) - grad_J(w0 - eps * e, X, y)) / (2 * eps) for e in np.eye(d)])
hess_err = np.max(np.abs(H - H_fd))
eigs = np.linalg.eigvalsh(H)
lam_xTx = np.linalg.eigvalsh(X.T @ X).max()
L_bound = lam_xTx / 4

# ============================================== Part 2.2
A = np.diag([1.0, 100.0])
mu, L = 1.0, 100.0
kappa = L / mu
w_start = np.array([10.0, 1.0])
TOL = 1e-10
tol_newton = 1e-14
f = lambda w: 0.5 * w @ A @ w
gradf = lambda w: A @ w


def gradient_descent(alpha, w0, tol=TOL, kmax=100000):
    w = w0.copy()
    norms = [np.linalg.norm(w)]
    while norms[-1] > tol and len(norms) <= kmax:
        w = w - alpha * gradf(w)
        norms.append(np.linalg.norm(w))
    return w, np.array(norms)


def gd_path(alpha, w0, n):
    P_arr = [w0.copy()]
    for _ in range(n):
        P_arr.append(P_arr[-1] - alpha * gradf(P_arr[-1]))
    return np.array(P_arr)


def newton(w0, kmax=10):
    w = w0.copy()
    norms = [np.linalg.norm(w)]
    path = [w.copy()]
    for _ in range(kmax):
        w = w - np.linalg.solve(A, gradf(w))
        norms.append(np.linalg.norm(w))
        path.append(w.copy())
        if norms[-1] <= tol_newton:
            break
    return np.array(norms), np.array(path)


def heavy_ball(alpha, beta, w0, tol=TOL, kmax=100000):
    wp = w0.copy()
    w = w0.copy()
    norms = [np.linalg.norm(w)]
    path = [w.copy()]
    while norms[-1] > tol and len(norms) <= kmax:
        wn = w - alpha * (A @ w) + beta * (w - wp)
        wp, w = w, wn
        norms.append(np.linalg.norm(w))
        path.append(w.copy())
    return np.array(norms), np.array(path)


alpha_star = 2 / (mu + L)
rate = (kappa - 1) / (kappa + 1)
alpha_L = 1 / L
_, n_opt = gradient_descent(alpha_star, w_start)
_, n_L = gradient_descent(alpha_L, w_start)
n_newton, p_newton = newton(w_start)
it_opt, it_L = len(n_opt) - 1, len(n_L) - 1

# bonus: heavy ball
sk = np.sqrt(kappa)
alpha_hb = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
beta_hb = ((sk - 1) / (sk + 1)) ** 2
n_hb, p_hb = heavy_ball(alpha_hb, beta_hb, w_start)
it_hb = len(n_hb) - 1
hb_rate = (sk - 1) / (sk + 1)
kap_list = [10, 25, 50, 100, 200, 400]
gd_it, hb_it = [], []
for kp in kap_list:
    A_kp = np.diag([1.0, float(kp)])
    L_kp = float(kp)
    w_tmp = w_start.copy()
    cnt_gd = 0
    while np.linalg.norm(w_tmp) > TOL and cnt_gd <= 100000:
        w_tmp = w_tmp - (2.0 / (L_kp + 1.0)) * (A_kp @ w_tmp)
        cnt_gd += 1
    gd_it.append(cnt_gd)
    s_kp = np.sqrt(kp)
    a_kp = 4 / (s_kp + 1) ** 2
    b_kp = ((s_kp - 1) / (s_kp + 1)) ** 2
    wp_t = w_start.copy()
    w_t = w_start.copy()
    cnt_hb = 0
    while np.linalg.norm(w_t) > TOL and cnt_hb <= 100000:
        wn_t = w_t - a_kp * (A_kp @ w_t) + b_kp * (w_t - wp_t)
        wp_t, w_t = w_t, wn_t
        cnt_hb += 1
    hb_it.append(cnt_hb)

# ============================================== Part 2.3
rs = np.random.default_rng(42)
A5 = rs.normal(size=(2, 5))
b5 = rs.normal(size=2)
x_closed = A5.T @ np.linalg.solve(A5 @ A5.T, b5)
x_pinv = np.linalg.pinv(A5) @ b5
res_eq = minimize(
    lambda x: 0.5 * x @ x,
    np.zeros(5),
    jac=lambda x: x,
    method="SLSQP",
    constraints={"type": "eq", "fun": lambda x: A5 @ x - b5, "jac": lambda x: A5},
    options={"ftol": 1e-14, "maxiter": 500},
)
x_kkt = np.array([1.5, 0.5])
mu_kkt = 1.0
res_ineq = minimize(
    lambda x: (x[0] - 2) ** 2 + (x[1] - 1) ** 2,
    np.zeros(2),
    method="SLSQP",
    jac=lambda x: np.array([2 * (x[0] - 2), 2 * (x[1] - 1)]),
    constraints={
        "type": "ineq",
        "fun": lambda x: 2 - x[0] - x[1],
        "jac": lambda x: np.array([-1.0, -1.0]),
    },
    options={"ftol": 1e-14, "maxiter": 500},
)
mu_num = -2 * (res_ineq.x[0] - 2)  # from stationarity 2(x1-2)+mu = 0

# ============================================== Summary
P("=" * 74)
P("TASK 2: CALCULUS & OPTIMIZATION - EXECUTION SUMMARY")
P("=" * 74)
P("[2.1] Logistic regression, N=%d, d=%d, rng=default_rng(42)" % (N, d))
P("  max |grad - central finite difference| : %.2e" % grad_err)
P("  max |Hessian - finite difference of grad|: %.2e" % hess_err)
P("  s_i = p_i(1-p_i) range                 : [%.4f, %.4f] (bound 0.25)" % (s.min(), s.max()))
P("  Hessian eigenvalues                    : %s" % np.array2string(eigs, precision=4))
P("  smallest eigenvalue (>0 => strictly convex): %.4f" % eigs.min())
P("  lambda_max(H) = %.3f <= lambda_max(X^T X)/4 = %.3f" % (eigs.max(), L_bound))
P("-" * 74)
P("[2.2] f(w)=0.5 w^T A w, A=diag(1,100), w0=(10,1), stop at ||w||<1e-10")
P("  kappa = %.0f, best step alpha* = 2/(mu+L) = %.6f, rate (k-1)/(k+1) = %.4f" % (kappa, alpha_star, rate))
P("  Newton    : ||w 1|| = %.2e (%d iteration)" % (n_newton[1], len(n_newton) - 1))
P("  GD alpha* : %d iterations" % it_opt)
P("  GD 1/L    : %d iterations" % it_L)
P("  predicted : ln(1e-10/||w0||)/ln(rate) = %.1f" % (np.log(TOL / np.linalg.norm(w_start)) / np.log(rate)))
P("-" * 74)
P("[2.3] Equality constraints, random 2x5 system (default_rng(42))")
P("  ||x_closed - x_pinv||  : %.2e" % np.linalg.norm(x_closed - x_pinv))
P("  ||x_closed - x_SLSQP|| : %.2e" % np.linalg.norm(x_closed - res_eq.x))
P("  ||A x - b||            : %.2e" % np.linalg.norm(A5 @ res_eq.x - b5))
P("  KKT problem: SLSQP x*  : (%.6f, %.6f)  analytic (1.5, 0.5)" % tuple(res_ineq.x))
P("  multiplier mu (SLSQP)  : %.6f  analytic 1" % mu_num)
P("  constraint x1+x2-2     : %.2e (active)" % (res_ineq.x.sum() - 2))
P("-" * 74)
P("[Bonus] Heavy-ball on the same problem")
P("  alpha* = 4/(sqrt(L)+sqrt(mu))^2 = %.6f, beta* = %.6f, rate = %.4f" % (alpha_hb, beta_hb, hb_rate))
P("  heavy ball: %d iterations  vs gradient descent: %d iterations" % (it_hb, it_opt))
P("  kappa     : %s" % kap_list)
P("  GD iters  : %s" % gd_it)
P("  HB iters  : %s" % hb_it)
P("=" * 74)

print("\n".join(lines))
open("output_task_02.txt", "w").write("\n".join(lines))

# ============================================== Figures
# Fig 2.2: Hessian structure
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
ax[0].hist(s, bins=20, color=BLUE, edgecolor="white")
ax[0].axvline(0.25, color=ORANGE, ls="--", lw=1.5, label="upper bound 1/4")
ax[0].set_xlabel(r"$s_i = p_i(1-p_i)$")
ax[0].set_ylabel("count")
ax[0].set_title(r"(a) Diagonal of S: $0 < s_i \leq 1/4$")
ax[0].legend(frameon=False, fontsize=8)

ax[1].bar(range(1, d + 1), eigs, color=BLUE, width=0.55)
ax[1].axhline(L_bound, color=ORANGE, ls="--", lw=1.5, label=r"$\lambda_{\max}(X^\top X)/4$")
ax[1].set_xticks(range(1, d + 1))
ax[1].set_xlabel("eigenvalue index")
ax[1].set_ylabel(r"$\lambda(H)$")
ax[1].set_title("(b) Hessian eigenvalues are all > 0")
ax[1].set_ylim(0, 62)
ax[1].legend(frameon=False, fontsize=8, loc="upper left")

t_grid = np.linspace(-3, 3, 200)
dirn = np.array([1.0, 0.5, -1.0])
Js = [nll(w0 + ti * dirn, X, y) for ti in t_grid]
ax[2].plot(t_grid, Js, color=BLUE, lw=2)
c1, c2 = Js[60], Js[140]
ax[2].plot([t_grid[60], t_grid[140]], [c1, c2], color=ORANGE, ls="--", lw=1.5, label="chord above curve")
ax[2].set_xlabel(r"$t\ (w = w_0 + t\cdot v)$")
ax[2].set_ylabel(r"$J(w)$")
ax[2].set_title("(c) Convex slice of J")
ax[2].legend(frameon=False)
plt.tight_layout()
plt.savefig("fig2_2_logistic.png", dpi=250)
plt.close()

# Fig 2.3: norm vs iteration, log scale
fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.6))
kmax_plot = 2600
ax[0].semilogy(np.arange(len(n_L)), n_L, color=VIOLET, lw=2, label=r"gradient descent, $\alpha=1/L$ (%d it.)" % it_L)
ax[0].semilogy(np.arange(len(n_opt)), n_opt, color=BLUE, lw=2, label=r"gradient descent, $\alpha^*=2/(\mu+L)$ (%d it.)" % it_opt)
ax[0].semilogy(np.arange(len(n_newton)), np.maximum(n_newton, 1e-17), "o", color=ORANGE, ms=8, label="Newton (1 iteration)")
kk = np.arange(0, it_opt + 1)
ax[0].semilogy(kk, np.linalg.norm(w_start) * rate**kk, color=GREY, ls=":", lw=1.5, label=r"theory $\|w_0\|(99/101)^k$")
ax[0].axhline(TOL, color=GREY, lw=0.8, ls="--")
ax[0].text(kmax_plot * 0.62, TOL * 1.8, "tolerance 1e-10", color=GREY, fontsize=8)
ax[0].set_xlabel("iteration k")
ax[0].set_ylabel(r"$\|w_k\|$ (log scale)")
ax[0].set_xlim(-30, kmax_plot)
ax[0].set_ylim(1e-18, 50)
ax[0].legend(frameon=False, fontsize=8, loc="upper right")
ax[0].set_title("(a) Norm vs iteration")

p_gd = gd_path(alpha_star, w_start, 60)
gx, gy = np.meshgrid(np.linspace(-1, 11, 400), np.linspace(-1.6, 1.6, 300))
ax[1].contour(gx, gy, 0.5 * (gx**2 + 100 * gy**2), levels=[1, 5, 20, 50, 100, 200, 400], colors="#cfcfcf", linewidths=0.8)
ax[1].plot(p_gd[:, 0], p_gd[:, 1], "o-", color=BLUE, ms=3, lw=1.2, label=r"GD, $\alpha^*$ (first 60 steps)")
ax[1].plot(p_newton[:2, 0], p_newton[:2, 1], "s-", color=ORANGE, ms=7, lw=2, label="Newton")
ax[1].plot(w_start[0], w_start[1], "^", color="k", ms=8, label=r"start $w_0=(10,1)$")
ax[1].plot(0, 0, "*", color="k", ms=11, label="minimiser")
ax[1].set_xlabel(r"$w^{(1)}$")
ax[1].set_ylabel(r"$w^{(2)}$")
ax[1].set_title("Newton cuts straight to 0; gradient descent zig-zags across the narrow valley")
ax[1].legend(frameon=False, fontsize=8, loc="lower left")
plt.tight_layout()
plt.savefig("fig2_3_norm.png", dpi=250)
plt.close()

# Fig 2.5: KKT geometry
fig, ax = plt.subplots(figsize=(5.6, 4.2))
xx = np.linspace(-0.5, 3.5, 10)
ax.fill_between(xx, -1.2, 2 - xx, color=BLUE, alpha=0.12, label=r"feasible $x_1+x_2 \leq 2$")
ax.plot(xx, 2 - xx, color=BLUE, lw=2)
ax.plot(2, 1, "o", color=GREY, ms=8, mfc="white", label="unconstrained min (2,1): infeasible")
ax.plot(x_kkt[0], x_kkt[1], "*", color=ORANGE, ms=15, label=r"constrained $x^*=(3/2, 1/2)$")
ax.annotate("", xy=(2.0, 1.0), xytext=x_kkt, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5))
ax.text(1.62, 0.68, r"$-\nabla f = \mu \nabla g$", color="#191919", fontsize=9)
ax.set_xlim(-0.5, 3.5)
ax.set_ylim(-1.2, 2.8)
ax.set_aspect("equal")
ax.set_xlabel(r"$x_1$")
ax.set_ylabel(r"$x_2$")
ax.set_title("Geometry of the KKT problem")
ax.legend(frameon=False, fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig("fig2_5_kkt.png", dpi=250)
plt.close()

# Fig 2.6: heavy ball
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].semilogy(np.arange(len(n_opt)), n_opt, color=BLUE, lw=2, label="Gradient descent (%d it.)" % it_opt)
ax[0].semilogy(np.arange(len(n_hb)), n_hb, color=ORANGE, lw=2, label="Heavy ball (%d it.)" % it_hb)
kk_hb = np.arange(0, it_hb + 1)
ax[0].semilogy(kk_hb, np.linalg.norm(w_start) * hb_rate**kk_hb * (1 + kk_hb), color=GREY, ls=":", lw=1.2,
               label=r"$(k+1)\rho^k$ envelope")
ax[0].set_xlim(-30, 1400)
ax[0].set_ylim(1e-12, 50)
ax[0].set_xlabel("iteration k")
ax[0].set_ylabel(r"$\|w_k\|$ (log scale)")
ax[0].set_title(r"(a) Convergence from $w_0=(10,1)$")
ax[0].legend(frameon=False, fontsize=8, loc="upper right")

ax[1].plot(kap_list, gd_it, "o-", color=BLUE, lw=2, label=r"GD: grows like $\kappa$")
ax[1].plot(kap_list, hb_it, "s-", color=ORANGE, lw=2, label=r"Heavy ball: grows like $\sqrt{\kappa}$")
ax[1].set_xlabel(r"condition number $\kappa$")
ax[1].set_ylabel("iterations to reach 1e-10")
ax[1].set_title("(b) Iteration count versus conditioning")
ax[1].legend(frameon=False, fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig("fig2_6_heavyball.png", dpi=250)
plt.close()

# Fig 2.1: console capture
def console_png(text, path):
    ls = text.split("\n")
    fig = plt.figure(figsize=(8.2, 0.27 * len(ls) + 0.5))
    fig.patch.set_facecolor("#121314")
    plt.text(0.015, 0.985, "\n".join(ls), family="DejaVu Sans Mono", fontsize=9.6, color="#dfe6ee", va="top", ha="left", linespacing=1.3)
    plt.axis("off")
    plt.savefig(path, dpi=220, facecolor=fig.get_facecolor())
    plt.close()
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (0x12, 0x13, 0x14))
    bb = ImageChops.difference(im, bg).getbbox()
    W, H = im.size
    im.crop((0, 0, W, min(H, bb[3] + 40))).save(path)


console_png("\n".join(lines), "fig2_1_console.png")

json.dump(
    {
        "grad_err": float(grad_err),
        "hess_err": float(hess_err),
        "s_range": [float(s.min()), float(s.max())],
        "hess_eigs": eigs.tolist(),
        "L_bound": float(L_bound),
        "gd_opt_iters": int(it_opt),
        "gd_1L_iters": int(it_L),
        "hb_iters": int(it_hb),
        "kap_list": kap_list,
        "gd_iters_by_kappa": gd_it,
        "hb_iters_by_kappa": hb_it,
    },
    open("results_task_02.json", "w"),
    indent=2,
)