# PUSL2098 – Advanced Mathematics for Artificial Intelligence

**Coursework C1: Mathematical Analysis for Artificial Intelligence**
BSc (Hons) Artificial Intelligence, in partnership with Plymouth University
**Group H** | Module leader: Ms. Hirushi Dilpriya | Deadline: 16 December 2026

This repository contains the Python code used to numerically verify the analytical derivations in our group report. Each task has its own script. All random experiments use `numpy.random.default_rng(42)`, so results are reproducible.

---

## Team

| Task | Topic | Student | ID | Script |
|------|-------|---------|----|--------|
| 1 | Linear Algebra & Representation | Sachithra Oshan | 27108827 | `task_01.py` |
| 2 | Calculus & Optimization (+ Bonus) | Savithna Wijesooriya | 27108842 | `task_02.py` |
| 3 | Probability & Statistics | Harsha Wijerathne | 27108840 | `task_03.py` |
| 4 | Information Theory & Model Selection | Dulara Dissanayake | 27108841 | `task_04.py` |
| 5 | Numerical Methods & Stability | Navarathnam Sri Ratheesh | 27108845 | `task_05.py` |

---

## What each task covers

**Task 1 – Linear Algebra & Representation**
- Ridge regression closed-form solution and proof that `XᵀX + NλI` is invertible
- Thin SVD, Moore–Penrose pseudo-inverse, spectral shrinkage factor
- Hand-computed SVD of a 3×2 matrix and best rank-1 approximation (Eckart–Young–Mirsky)
- 10 automated assertions at tolerance 1e-12

**Task 2 – Calculus & Optimization**
- Convexity of logistic regression (gradient and Hessian vs. finite differences)
- Newton's method vs. gradient descent on `f(w) = ½ wᵀ diag(1,100) w`
- Equality constraints (minimum-norm solution) and KKT conditions (SciPy SLSQP check)
- Bonus: heavy-ball momentum

**Task 3 – Probability & Statistics**
- Poisson–Gamma conjugate inference (MLE, posterior, MAP)
- MLE = least squares; MAP with Gaussian prior = ridge regression
- EM algorithm for a 1-D two-component Gaussian mixture (log-space, variance floor)

**Task 4 – Information Theory & Model Selection**
- Cross-entropy = entropy + KL divergence, and its link to maximum likelihood
- Mutual information (entropy form and KL form)
- AIC vs. BIC vs. 5-fold cross-validation for polynomial degree selection (300 repeats)

**Task 5 – Numerical Methods & Stability**
- Catastrophic cancellation in `(1 − cos x)/x²` and the half-angle fix
- Naive vs. log-sum-exp stable softmax
- Composite trapezoidal rule and Richardson extrapolation (Romberg) for `∫₀¹ e^(−x²) dx`

---

## Requirements

- Python **3.10 or newer** (developed and tested on Python 3.13–3.15)
- The following libraries:

| Library | Used in |
|---------|---------|
| NumPy | All tasks |
| Matplotlib | All tasks |
| SciPy | Tasks 2, 3, 5 |
| Pillow | Tasks 2, 4 (console screenshot images) |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/harshaprageeth032-hue/PUSL2098-Advanced-Math-AI.git
cd PUSL2098-Advanced-Math-AI
```

### 2. (Recommended) Create a virtual environment

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install the libraries

```bash
pip install numpy scipy matplotlib pillow
```

Or, if a `requirements.txt` is included:

```bash
pip install -r requirements.txt
```

Suggested `requirements.txt`:

```
numpy
scipy
matplotlib
pillow
```

### 4. Verify the installation

```bash
python -c "import numpy, scipy, matplotlib, PIL; print('All libraries installed')"
```

---

## Running the code

Tasks 2 and 4 save figures into a `fig/` folder, so create it first:

**Windows**
```bash
mkdir fig
```

**macOS / Linux**
```bash
mkdir -p fig
```

Then run each script from the repository root (use `python3` on macOS/Linux):

```bash
python task_01.py
python task_02.py
python task_03.py
python task_04.py
python task_05.py
```

---

## Outputs

| Script | Console output | Files generated |
|--------|----------------|-----------------|
| `task_01.py` | Verification summary (all 10 assertions) | `fig1_1_ridge_shrinkage.png`, `fig1_2_svd_approximation.png` |
| `task_02.py` | Execution summary for Parts 2.1–2.3 and bonus | `output_task_02.txt`, `fig/fig2_1_console.png` to `fig/fig2_6_heavyball.png` |
| `task_03.py` | EM convergence and parameter table | `gmm_fitted_density.png`, `gmm_log_likelihood.png` |
| `task_04.py` | Execution summary for Parts 4.1–4.3 | `output_task_04.txt`, `picks.npy`, `results.json`, `fig/fig4_0_console.png` to `fig/fig4_5_repeat.png` |
| `task_05.py` | Cancellation, softmax and quadrature results | `fig5_1_stability.png`, `fig5_2_quadrature.png` |

Note: `task_03.py` and `task_05.py` call `plt.show()`, so plot windows will open. Close each window to let the script continue.

---

## Key results (expected output)

| Task | Result |
|------|--------|
| 1 | Singular values √6 ≈ 2.449490 and 2; rank-1 error `‖A − A₁‖_F = 2 = σ₂` |
| 2 | Newton converges in 1 iteration; GD with best step takes 1267 iterations; heavy-ball takes 145; KKT solution `x* = (3/2, 1/2)` with `μ* = 1` |
| 3 | EM converges at iteration 24 with strictly non-decreasing log-likelihood; estimates close to true parameters |
| 4 | `I(X;Y) = 0.2781` bits; AIC, BIC and CV all pick degree 3 on the single data set; over 300 data sets BIC is correct 85.7% of the time |
| 5 | Naive formula gives 100% relative error at `x = 1e-8`; stable form gives 0.5; observed trapezoidal order p = 2.0022; Richardson reduces the error by about 482× |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'scipy'` | Run `pip install scipy` |
| `ModuleNotFoundError: No module named 'PIL'` | Run `pip install pillow` |
| `FileNotFoundError: fig/...` | Create the `fig` folder (see "Running the code") |
| `python` not recognised | Use `python3`, or reinstall Python and tick "Add Python to PATH" |
| Plot window blocks the script | Close the window, or set the backend with `matplotlib.use("Agg")` |
| Slightly different last decimal digits | Different NumPy/SciPy versions or CPUs can change values at around 1e-16 |

---

## Repository structure

```
PUSL2098-Advanced-Math-AI/
├── task_01.py        # Linear Algebra & Representation
├── task_02.py        # Calculus & Optimization (+ bonus)
├── task_03.py        # Probability & Statistics (EM for GMM)
├── task_04.py        # Information Theory & Model Selection
├── task_05.py        # Numerical Methods & Stability
├── fig/              # Generated figures (Tasks 2 and 4)
└── README.md
```

---

## Academic integrity and AI declaration

This is the independent work of Group H. Generative AI was used in an assistive role only (Assisted Work: A2, A5, A6, A8, A9, A10), as declared in the signed Generative AI Declaration in the submitted report. All students reviewed and can explain every derivation and line of code.

---

## License

This repository is submitted for academic assessment at Plymouth University (via NSBM). Please do not copy it for your own coursework submissions.
