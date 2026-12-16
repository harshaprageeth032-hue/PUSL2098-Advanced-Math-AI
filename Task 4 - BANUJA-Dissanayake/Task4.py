"""PUSL2098 Task 4: Information Theory & Model Selection  (task_04.py)
Run: python task_04.py   (needs numpy, matplotlib)
All random numbers use numpy.random.default_rng(42) so results are reproducible."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


# ============================================== Information measures (stable)
def entropy(p, base=np.e):
    p = np.asarray(p, float).ravel()
    p = p[p > 0]
    return -np.sum(p * np.log(p)) / np.log(base)


def cross_entropy(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    m = p > 0
    return -np.sum(p[m] * np.log(q[m]))


def kl(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    m = p > 0
    return np.sum(p[m] * (np.log(p[m]) - np.log(q[m])))


# ============================================== Part 4.1
rng = np.random.default_rng(42)
p = rng.dirichlet(np.ones(5))
q = rng.dirichlet(np.ones(5))
CE, Hp, KL = cross_entropy(p, q), entropy(p), kl(p, q)
decomp_err = abs(CE - (Hp + KL))

p2 = rng.dirichlet(np.ones(8))
q2 = rng.dirichlet(np.ones(8))
decomp_err2 = abs(cross_entropy(p2, q2) - (entropy(p2) + kl(p2, q2)))

theta_true = 0.3
data = (rng.random(1000) < theta_true).astype(int)
grid = np.round(np.linspace(0.001, 0.999, 999), 3)
k1 = data.sum()
n = data.size
emp_ce = -(k1 / n) * np.log(grid) - (1 - k1 / n) * np.log(1 - grid)  # empirical cross-entropy
theta_grid = grid[np.argmin(emp_ce)]
theta_mean = data.mean()

P("=" * 74)
P("TASK 4: INFORMATION THEORY & MODEL SELECTION - EXECUTION SUMMARY")
P("=" * 74)
P("[4.1] H(p,q) = H(p) + KL(p||q) on two random distributions (rng 42)")
P("  H(p)=%.6f  KL(p||q)=%.6f  H(p,q)=%.6f nats" % (Hp, KL, CE))
P("  |H(p,q) - (H(p)+KL)| : %.1e (5 outcomes)   %.1e (8 outcomes)" % (decomp_err, decomp_err2))
P("  Bernoulli(0.3), n=1000: ones=%d" % k1)
P("  grid minimiser of empirical cross-entropy : %.4f" % theta_grid)
P("  sample mean (closed-form MLE)             : %.4f" % theta_mean)
P("-" * 74)

# ============================================== Part 4.2
J = np.array([[0.4, 0.1], [0.1, 0.4]])
px, py = J.sum(1), J.sum(0)
HX, HY, HXY = entropy(px, 2), entropy(py, 2), entropy(J, 2)
I_ent = HX + HY - HXY
I_kl = np.sum(J * np.log(J / np.outer(px, py)) / np.log(2))

P("[4.2] Joint p = [[0.4,0.1],[0.1,0.4]]   (bits)")
P("  H(X)=%.4f  H(Y)=%.4f  H(X,Y)=%.4f" % (HX, HY, HXY))
P("  I(X;Y) = H(X)+H(Y)-H(X,Y) = %.4f" % I_ent)
P("  I(X;Y) = KL(p(x,y)||p(x)p(y)) = %.4f" % I_kl)
P("-" * 74)

# ============================================== Part 4.3
def true_f(x):
    return x**3 - 2 * x + 0.5


SIGMA, N_PTS, MAXD, FOLDS, X_LO, X_HI = 1.5, 40, 9, 5, -2.0, 2.0


def make_data(g):
    x = g.uniform(X_LO, X_HI, N_PTS)
    return x, true_f(x) + g.normal(0, SIGMA, N_PTS)


def design(x, d):
    return np.vander(x / X_HI, d + 1, increasing=True)  # x scaled to [-1, 1]


def scores(x, y, g):
    n = len(x)
    idx = g.permutation(n)
    folds = np.array_split(idx, FOLDS)
    out = dict(rss=[], aic=[], bic=[], cv=[], cond=[])
    for d in range(1, MAXD + 1):
        V = design(x, d)
        c, *_ = np.linalg.lstsq(V, y, rcond=None)
        rss = np.sum((y - V @ c) ** 2)
        k = d + 2
        ll = -0.5 * n * (np.log(2 * np.pi * rss / n) + 1)  # maximised Gaussian log-lik
        out["rss"].append(rss)
        out["aic"].append(-2 * ll + 2 * k)
        out["bic"].append(-2 * ll + k * np.log(n))
        out["cond"].append(np.linalg.cond(V))
        e = 0.0
        for f in folds:
            tr = np.setdiff1d(idx, f)
            ct, *_ = np.linalg.lstsq(V[tr], y[tr], rcond=None)
            e += np.sum((y[f] - V[f] @ ct) ** 2)
        out["cv"].append(e / n)
    return {k: np.array(v) for k, v in out.items()}


g = np.random.default_rng(42)
x, y = make_data(g)
S = scores(x, y, g)
best = {k: 1 + int(np.argmin(S[k])) for k in ("aic", "bic", "cv")}

P("[4.3] Cubic y = x^3 - 2x + 0.5 + N(0,1.5^2), n=%d, x~U(%.0f,%.0f), degrees 1..9, %d-fold CV" % (N_PTS, X_LO, X_HI, FOLDS))
P("  %-3s %9s %10s %10s %10s" % ("deg", "RSS", "AIC", "BIC", "CV-MSE"))
for d in range(1, MAXD + 1):
    P("  %-3d %9.3f %10.3f %10.3f %10.4f" % (d, S["rss"][d - 1], S["aic"][d - 1], S["bic"][d - 1], S["cv"][d - 1]))
P("  selected degree: AIC=%d  BIC=%d  CV=%d   (true degree = 3)" % (best["aic"], best["bic"], best["cv"]))

R = 300
picks = {k: [] for k in ("aic", "bic", "cv")}
for _ in range(R):
    xr, yr = make_data(g)
    Sr = scores(xr, yr, g)
    for k in picks:
        picks[k].append(1 + int(np.argmin(Sr[k])))
picks = {k: np.array(v) for k, v in picks.items()}

P("  Repeated on %d new data sets (same generator):" % R)
for k, nm in (("aic", "AIC"), ("bic", "BIC"), ("cv", "5-fold CV")):
    P(
        "    %-9s picks degree 3 in %5.1f%% | over-fits (>3) %5.1f%% | under-fits (<3) %5.1f%%"
        % (nm, 100 * np.mean(picks[k] == 3), 100 * np.mean(picks[k] > 3), 100 * np.mean(picks[k] < 3))
    )
agree = np.mean((picks["aic"] == picks["bic"]) & (picks["bic"] == picks["cv"]))
P("  all three criteria agree in %.1f%% of data sets; AIC != BIC in %.1f%%" % (100 * agree, 100 * np.mean(picks["aic"] != picks["bic"])))
dis = np.where((picks["aic"] != picks["bic"]) | (picks["bic"] != picks["cv"]))[0][:3]
for j in dis:
    P("    e.g. data set #%d: AIC=%d  BIC=%d  CV=%d" % (j + 1, picks["aic"][j], picks["bic"][j], picks["cv"][j]))
P("  max condition number of scaled design matrix (degree 9): %.1f" % S["cond"].max())
P("=" * 74)

print("\n".join(lines))
open("output_task_04.txt", "w").write("\n".join(lines))
np.save("picks.npy", np.vstack([picks["aic"], picks["bic"], picks["cv"]]))

# ============================================== Figures
# Fig 4.1
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].bar(["H(p)", "KL(p||q)", "sum", "H(p,q)"], [Hp, KL, Hp + KL, CE], color=[BLUE, ORANGE, "#9ac0f0", AQUA], width=0.6)
for i, v in enumerate([Hp, KL, Hp + KL, CE]):
    ax[0].text(i, v + 0.02, "%.4f" % v, ha="center", fontsize=8)
ax[0].set_ylabel("nats")
ax[0].set_title("(a) H(p,q) = H(p) + KL(p||q)   (|diff| = %.0e)" % decomp_err)

ax[1].plot(grid, emp_ce, color=BLUE, lw=2)
ax[1].axvline(theta_mean, color=ORANGE, ls="--", lw=1.5, label="sample mean = grid min = %.4f" % theta_mean)
ax[1].axvline(theta_true, color=GREY, ls=":", lw=1.5, label="true θ = 0.3")
ax[1].set_xlabel("θ")
ax[1].set_ylabel("empirical cross-entropy")
ax[1].set_ylim(0.5, 2.5)
ax[1].set_title("(b) Minimising cross-entropy = MLE")
ax[1].legend(frameon=False, fontsize=8, loc="upper center")
plt.tight_layout()
plt.savefig("fig4_1_crossentropy.png", dpi=250)
plt.close()

# Fig 4.2
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1, 1.25]})
ax[0].imshow(J, cmap="Blues", vmin=0, vmax=0.5)
for i in range(2):
    for j in range(2):
        ax[0].text(j, i, "%.1f" % J[i, j], ha="center", va="center", fontsize=13, color="white" if J[i, j] > 0.25 else "#191919")
ax[0].set_xticks([0, 1])
ax[0].set_yticks([0, 1])
ax[0].set_ylabel("x")
ax[0].set_xlabel("y")
ax[0].grid(False)
ax[0].set_title("(a) Joint p(x, y)")

vals = [HX, HY, HXY, I_ent]
labs = ["H(X)", "H(Y)", "H(X,Y)", "I(X;Y)"]
ax[1].bar(labs, vals, color=[BLUE, BLUE, VIOLET, ORANGE], width=0.6)
for i, v in enumerate(vals):
    ax[1].text(i, v + 0.03, "%.4f" % v, ha="center", fontsize=8.5)
ax[1].set_ylabel("bits")
ax[1].set_ylim(0, 2.0)
ax[1].set_title("(b) Entropies and mutual information")
plt.tight_layout()
plt.savefig("fig4_2_mutualinfo.png", dpi=250)
plt.close()

# Fig 4.3
fig, ax = plt.subplots(figsize=(6.8, 4.0))
xs = np.linspace(X_LO, X_HI, 400)
ax.scatter(x, y, s=22, color=GREY, zorder=3, label="data (n = 40)")
ax.plot(xs, true_f(xs), color="#191919", lw=2.4, label="true cubic")
for d, c, ls in ((1, VIOLET, "-"), (3, BLUE, "-"), (5, ORANGE, "--"), (9, AQUA, "-")):
    V = design(x, d)
    cc, *_ = np.linalg.lstsq(V, y, rcond=None)
    ax.plot(xs, design(xs, d) @ cc, color=c, ls=ls, lw=1.6, label="degree %d" % d)
ax.set_ylim(-9, 9)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
plt.tight_layout()
plt.savefig("fig4_3_fits.png", dpi=250)
plt.close()

# Fig 4.4
degs = np.arange(1, MAXD + 1)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
ax[0].plot(degs, S["aic"] - S["aic"].min(), "o-", color=BLUE, lw=2, label="AIC")
ax[0].plot(degs, S["bic"] - S["bic"].min(), "s--", color=ORANGE, lw=2, label="BIC")
ax[0].set_yscale("symlog", linthresh=1)
ax[0].set_xlabel("polynomial degree")
ax[0].set_ylabel("criterion − its minimum (symlog)")
ax[0].set_title("(a) AIC and BIC")
ax[0].legend(frameon=False)

ax[1].semilogy(degs, S["cv"], "^-", color=VIOLET, lw=2)
ax[1].plot(best["cv"], S["cv"][best["cv"] - 1], "o", mfc="none", mec=ORANGE, ms=13, mew=2)
ax[1].set_xlabel("polynomial degree")
ax[1].set_ylabel("5-fold CV mean squared error")
ax[1].set_title("(b) Cross-validation")
for a in ax:
    a.set_xticks(degs)
    a.axvline(3, color=GREY, ls=":", lw=1)
plt.tight_layout()
plt.savefig("fig4_4_criteria.png", dpi=250)
plt.close()

# Fig 4.5
fig, ax = plt.subplots(figsize=(7.4, 3.6))
wdt = 0.27
for j, (k, nm, c) in enumerate((("aic", "AIC", BLUE), ("bic", "BIC", ORANGE), ("cv", "5-fold CV", VIOLET))):
    cnt = np.array([np.sum(picks[k] == d) for d in degs]) / R * 100
    ax.bar(degs + (j - 1) * wdt, cnt, width=wdt - 0.03, color=c, label=nm)
ax.set_xticks(degs)
ax.set_xlabel("degree selected")
ax.set_ylabel("% of 300 data sets")
ax.legend(frameon=False)
ax.set_title("Degree chosen by each criterion (true degree = 3)")
plt.tight_layout()
plt.savefig("fig4_5_repeat.png", dpi=250)
plt.close()

# Fig 4.0 console capture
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


console_png("\n".join(lines), "fig4_0_console.png")

# Tables for report
json.dump(
    {
        "rss": S["rss"].tolist(),
        "aic": S["aic"].tolist(),
        "bic": S["bic"].tolist(),
        "cv": S["cv"].tolist(),
        "best": best,
        "freq": {k: [int(np.sum(picks[k] == d)) for d in degs] for k in picks},
    },
    open("results.json", "w"),
    indent=2,
)
```[cite: 60, 61, 62]
