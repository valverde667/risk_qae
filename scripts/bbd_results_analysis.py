import pandas as pd
import numpy as np
from numpy.linalg import lstsq
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

# =============================================================================
# Step 1: Load and inspect
# =============================================================================

df = pd.read_csv("runs/bbd_results.csv")

# Quick sanity checks
print("Total rows:", len(df))
print("Alpha levels:", df["alpha"].unique())
print("Design points:", sorted(df["run"].unique()))
print("Reps per design point:\n", df[df["alpha"] == 0.99].groupby("run")["rep"].count())
print()

# We work exclusively at alpha=0.99 from here on
df99 = df[df["alpha"] == 0.99].copy()

print("TVaR(0.99) relative error — raw summary:")
print(df99.groupby("run")["tvar_rel_err"].describe().round(4))

# =============================================================================
# Step 2: Per-design-point summary
# =============================================================================

# We use the median rather than the mean as our response variable.
# The relative error distribution across repetitions is right-skewed —
# occasional poor MLE fits produce large outliers, particularly at low
# shot budgets. The median is robust to these and better represents
# typical pipeline behavior at each design point.

summary = (
    df99.groupby(["run", "x1", "x2", "x3", "N", "n_q", "n_seg"])
    .agg(
        y_median=("tvar_rel_err", "median"),
        y_mean=("tvar_rel_err", "mean"),
        y_std=("tvar_rel_err", "std"),
        y_iqr=("tvar_rel_err", lambda x: x.quantile(0.75) - x.quantile(0.25)),
        n=("rep", "count"),
    )
    .reset_index()
)

print("Per-design-point summary:")
print(
    summary[
        ["run", "N", "n_q", "n_seg", "y_median", "y_mean", "y_std", "y_iqr", "n"]
    ].to_string(index=False)
)
print()
print(
    f"Response range: [{summary['y_median'].min():.4f}, {summary['y_median'].max():.4f}]"
)
print(f"Max/min ratio:  {summary['y_median'].max() / summary['y_median'].min():.1f}x")

# =============================================================================
# Step 3: Log transform the response
# =============================================================================

# A 71x range in the response violates the constant-variance assumption of
# Ordinary lease squaures (OLS). Design points with large errors (e.g. run 9)
# would dominate the fit and pull predictions negative at low-error
# configurations — exactly what we observed when fitting on the raw scale.
#
# Taking the natural log stabilizes variance across the design space and
# maps the multiplicative structure of the error (each factor roughly
# multiplies the error by some factor) into an additive one that OLS
# can handle cleanly. Predictions on the log scale are transformed back
# via exp() to recover relative error units.

summary["log_y"] = np.log(summary["y_median"])

print("Log-transformed responses:")
print(summary[["run", "N", "n_q", "n_seg", "y_median", "log_y"]].to_string(index=False))
print()
print(
    f"Log response range: [{summary['log_y'].min():.4f}, {summary['log_y'].max():.4f}]"
)
print(f"Log response std:    {summary['log_y'].std():.4f}")

# Quick visual check — log responses should look much more uniform
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].bar(summary["run"], summary["y_median"], color="steelblue")
axes[0].set_xlabel("Design point")
axes[0].set_ylabel("Median TVaR(0.99) rel. error")
axes[0].set_title("Raw scale")
axes[0].set_xticks(summary["run"])

axes[1].bar(summary["run"], summary["log_y"], color="tomato")
axes[1].set_xlabel("Design point")
axes[1].set_ylabel("log(Median TVaR(0.99) rel. error)")
axes[1].set_title("Log scale")
axes[1].set_xticks(summary["run"])

fig.tight_layout()
plt.savefig("log_transform_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved log_transform_comparison.png")

# =============================================================================
# Step 4: Build the design matrix
# =============================================================================

# The second-order RSM model is:
#
#   log(y) = b0
#            + b1*x1 + b2*x2 + b3*x3          (main effects)
#            + b4*x1^2 + b5*x2^2 + b6*x3^2    (quadratic effects)
#            + b7*x1*x2 + b8*x1*x3 + b9*x2*x3 (interaction effects)
#
# We build this column by column from the coded factor values.
# Working in coded units [-1, +1] is important — it ensures the columns
# are on the same scale so coefficients are directly comparable, and it
# makes the quadratic terms orthogonal to the main effects at the
# design points.

X = summary[["x1", "x2", "x3"]].values.astype(float)

x1 = X[:, 0]
x2 = X[:, 1]
x3 = X[:, 2]

# Assemble column by column so each term is explicit and inspectable
M = np.column_stack(
    [
        np.ones(len(X)),  # intercept
        x1,  # main effect: N
        x2,  # main effect: n_q
        x3,  # main effect: n_seg
        x1**2,  # quadratic: N^2
        x2**2,  # quadratic: n_q^2
        x3**2,  # quadratic: n_seg^2
        x1 * x2,  # interaction: N * n_q
        x1 * x3,  # interaction: N * n_seg
        x2 * x3,  # interaction: n_q * n_seg
    ]
)

col_labels = [
    "intercept",
    "x1",
    "x2",
    "x3",
    "x1^2",
    "x2^2",
    "x3^2",
    "x1*x2",
    "x1*x3",
    "x2*x3",
]

print("Design matrix M  (15 rows x 10 columns):")
print(pd.DataFrame(M, columns=col_labels, index=summary["run"].values).to_string())
print()
print(f"Shape: {M.shape}")
print(f"Rank:  {np.linalg.matrix_rank(M)}")
print()

# Condition number tells us how well-conditioned the normal equations are.
# A large condition number (>> 1000) would indicate near-collinearity.
print(f"Condition number of M: {np.linalg.cond(M):.1f}")

# =============================================================================
# Step 5: Fit the OLS model on the log scale
# =============================================================================

# numpy's lstsq solves the normal equations numerically.
# It returns:
#   beta      — the coefficient vector (10 values)
#   residuals — sum of squared residuals (only returned when M is full rank)
#   rank      — numerical rank of M
#   sv        — singular values of M (useful for diagnosing ill-conditioning)

y = summary["log_y"].values

beta, _, rank, sv = lstsq(M, y, rcond=None)

# Fitted values and residuals
y_hat = M @ beta
residuals = y - y_hat

# Model fit statistics
n, p = M.shape
ss_res = np.sum(residuals**2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2 = 1 - ss_res / ss_tot
mse = ss_res / (n - p)  # mean squared error on log scale
rmse = np.sqrt(mse)

print("Fitted coefficients:")
for label, b in zip(col_labels, beta):
    print(f"  {label:>12s}:  {b:+.6f}")

print()
print(f"R²   = {r2:.4f}")
print(f"MSE  = {mse:.6f}  (log scale)")
print(f"RMSE = {rmse:.6f}  (log scale)")
print()

print("Fitted vs actual (log scale):")
print(
    f"  {'run':>4}  {'y':>8}  {'y_hat':>8}  {'resid':>8}  {'exp(y)':>8}  {'exp(yhat)':>10}"
)
print("  " + "-" * 55)
for i, row in summary.iterrows():
    print(
        f"  {int(row.run):>4}  {y[i]:>8.4f}  {y_hat[i]:>8.4f}  "
        f"{residuals[i]:>+8.4f}  {row.y_median:>8.4f}  {np.exp(y_hat[i]):>10.4f}"
    )

# =============================================================================
# Step 6: Coefficient significance table
# =============================================================================

# Under OLS assumptions, the variance of each coefficient estimate is:
#
#   Var(beta_hat) = MSE * (M^T M)^{-1}
#
# The standard error of beta_i is the square root of the i-th diagonal
# element. The t-statistic is:
#
#   t_i = beta_i / SE(beta_i)
#
# which follows a t-distribution with (n - p) degrees of freedom under H0.
# The two-sided p-value is then 2 * P(T > |t_i|).


# Covariance matrix of coefficients
cov_beta = mse * np.linalg.inv(M.T @ M)
se = np.sqrt(np.diag(cov_beta))
t_stats = beta / se
dof = n - p
p_vals = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=dof))

print(f"Degrees of freedom: n - p = {n} - {p} = {dof}")
print()
print(
    f"{'Term':<14} {'Coefficient':>12} {'Std Error':>10} {'t':>8} {'p-value':>10}  Sig"
)
print("-" * 62)
for label, b, s, t, p in zip(col_labels, beta, se, t_stats, p_vals):
    if p < 0.001:
        sig = "***"
    elif p < 0.01:
        sig = "**"
    elif p < 0.05:
        sig = "*"
    else:
        sig = ""
    print(f"{label:<14} {b:>12.4f} {s:>10.4f} {t:>8.3f} {p:>10.4f}  {sig}")

print()
print("Significance codes:  *** p<0.001   ** p<0.01   * p<0.05")
print()

# Summary of which terms are significant
sig_terms = [l for l, p in zip(col_labels, p_vals) if p < 0.05]
insig_terms = [l for l, p in zip(col_labels, p_vals) if p >= 0.05]
print(f"Significant terms ({len(sig_terms)}):   {sig_terms}")
print(f"Insignificant terms ({len(insig_terms)}): {insig_terms}")

# =============================================================================
# Step 7: Lack-of-fit test
# =============================================================================

# The lack-of-fit test asks: is the second-order polynomial an adequate
# approximation to the true response surface, or is there systematic
# structure in the residuals that the model is missing?
#
# To answer this we need two independent estimates of error:
#
#   Pure error (PE): variability among the three center point replications
#   (runs 13, 14, 15). These are identical settings so any difference
#   between them is purely random experimental error, not model error.
#
#   Lack-of-fit (LOF): the remaining residual variation after removing
#   pure error. If the model is adequate, LOF and PE should be estimating
#   the same quantity and their ratio (the F statistic) should be close to 1.
#
# H0: the second-order model is adequate (no lack of fit)
# H1: there is systematic lack of fit
#
# A large F and small p-value would mean the model is missing something.
# A non-significant result (p >> 0.05) means the model is adequate.

# Pure error from center point replications (runs 13, 14, 15)
center_runs = summary[summary["run"].isin([13, 14, 15])]["log_y"].values

ss_pe = np.sum((center_runs - center_runs.mean()) ** 2)
df_pe = len(center_runs) - 1  # 2 degrees of freedom

# Total residual SS and df from the fitted model
ss_res_total = np.sum(residuals**2)
df_res_total = n - p  # 15 - 10 = 5

# Lack-of-fit by subtraction
ss_lof = ss_res_total - ss_pe
df_lof = df_res_total - df_pe  # 5 - 2 = 3

# Mean squares
ms_pe = ss_pe / df_pe
ms_lof = ss_lof / df_lof

# F statistic
F_lof = ms_lof / ms_pe
p_lof = 1 - stats.f.cdf(F_lof, df_lof, df_pe)

print("Lack-of-Fit Test")
print("=" * 45)
print(f"{'Source':<20} {'SS':>8}  {'df':>4}  {'MS':>8}  {'F':>8}  {'p-value':>8}")
print("-" * 45)
print(
    f"{'Lack of fit':<20} {ss_lof:>8.4f}  {df_lof:>4}  {ms_lof:>8.4f}  {F_lof:>8.3f}  {p_lof:>8.4f}"
)
print(f"{'Pure error':<20} {ss_pe:>8.4f}  {df_pe:>4}  {ms_pe:>8.4f}")
print(f"{'Residual (total)':<20} {ss_res_total:>8.4f}  {df_res_total:>4}")
print()
print(f"Center point responses (log scale): {center_runs.round(4)}")
print(f"Center point mean:                   {center_runs.mean():.4f}")
print(f"Center point spread (SS):            {ss_pe:.6f}")
print()

if p_lof > 0.05:
    print(f"Conclusion: No significant lack of fit (F={F_lof:.3f}, p={p_lof:.4f}).")
    print("The second-order polynomial is an adequate approximation")
    print("to the true response surface over the design region.")
else:
    print(
        f"Conclusion: Significant lack of fit detected (F={F_lof:.3f}, p={p_lof:.4f})."
    )
    print("Consider a higher-order model or investigate outlying design points.")

# =============================================================================
# Step 8: Stationary point
# =============================================================================

# The stationary point is the combination of (x1, x2, x3) where the
# gradient of the fitted surface is zero — i.e. the predicted optimum.
#
# The fitted model is:
#   f(x) = b0 + b1*x1 + b2*x2 + b3*x3
#              + b4*x1^2 + b5*x2^2 + b6*x3^2
#              + b7*x1*x2 + b8*x1*x3 + b9*x2*x3
#
# Taking partial derivatives and setting to zero gives a linear system:
#
#   df/dx1 = b1 + 2*b4*x1 + b7*x2 + b8*x3 = 0
#   df/dx2 = b2 + b7*x1 + 2*b5*x2 + b9*x3 = 0
#   df/dx3 = b3 + b8*x1 + b9*x2 + 2*b6*x3 = 0
#
# In matrix form:  B @ x_stat = -b_linear
# where B is the matrix of second-order coefficients and b_linear is
# the vector of main effect coefficients.

b0, b1, b2, b3, b4, b5, b6, b7, b8, b9 = beta

# Matrix of second derivatives (the Hessian of the quadratic surface)
B = np.array([[2 * b4, b7, b8], [b7, 2 * b5, b9], [b8, b9, 2 * b6]])

# Vector of main effects
b_linear = np.array([b1, b2, b3])

print("Hessian matrix B:")
print(B.round(4))
print()

# Solve for stationary point
x_stat = np.linalg.solve(B, -b_linear)
print(f"Stationary point (coded units):")
print(f"  x1 = {x_stat[0]:+.4f}  (N)")
print(f"  x2 = {x_stat[1]:+.4f}  (n_q)")
print(f"  x3 = {x_stat[2]:+.4f}  (n_seg density r)")
print()

# Check whether stationary point lies within the design region [-1,1]^3
within = all(abs(x_stat) <= 1)
print(f"Within design region [-1,1]^3: {within}")
print(
    f"  |x1|={abs(x_stat[0]):.3f}  |x2|={abs(x_stat[1]):.3f}  |x3|={abs(x_stat[2]):.3f}"
)
print()

# Classify stationary point via eigenvalues of the Hessian
# All positive eigenvalues -> minimum
# All negative            -> maximum
# Mixed                   -> saddle point
eigenvalues = np.linalg.eigvals(B)
print(f"Hessian eigenvalues: {eigenvalues.round(4)}")
if all(eigenvalues > 0):
    nature = "minimum (bowl shaped — this is a true optimum)"
elif all(eigenvalues < 0):
    nature = "maximum"
else:
    nature = "saddle point"
print(f"Stationary point is a: {nature}")
print()

# Convert to natural units
N_stat = 50_000 + 30_000 * x_stat[0]
nq_stat = 8 + 2 * x_stat[1]
r_stat = 0.5 + 0.5 * x_stat[2]
nseg_stat = r_stat * nq_stat

print("Stationary point (natural units):")
print(f"  N     = {N_stat:,.0f} shots")
print(f"  n_q   = {nq_stat:.2f} qubits")
print(f"  r     = {r_stat:.3f}  (encoding density)")
print(f"  n_seg = {nseg_stat:.2f}")
print()

# Practical rounding to nearest feasible configuration
N_practical = 64_000
nq_practical = 8
nseg_practical = 6  # r = 6/8 = 0.75, closest integer satisfying constraint
print("Nearest feasible configuration:")
print(f"  N     = {N_practical:,} shots")
print(f"  n_q   = {nq_practical} qubits")
print(f"  n_seg = {nseg_practical}  (r = {nseg_practical/nq_practical:.3f})")
print()

# Predicted response at stationary point
x_s = x_stat
v_stat = np.array(
    [
        1,
        x_s[0],
        x_s[1],
        x_s[2],
        x_s[0] ** 2,
        x_s[1] ** 2,
        x_s[2] ** 2,
        x_s[0] * x_s[1],
        x_s[0] * x_s[2],
        x_s[1] * x_s[2],
    ]
)
log_y_stat = beta @ v_stat
y_stat = np.exp(log_y_stat)

print(f"Predicted log(TVaR rel_err) at stationary point: {log_y_stat:.4f}")
print(
    f"Predicted TVaR(0.99) relative error:             {y_stat:.4f}  ({y_stat*100:.2f}%)"
)

# =============================================================================
# Step 9: Response surface plots
# =============================================================================

# We produce three contour plots, one for each pair of factors, holding
# the third factor fixed at its stationary point value. This gives a
# cross-sectional view of the fitted surface around the optimum.
#
# Predictions are made on the log scale and transformed back via exp()
# so the contours are in interpretable relative error units.


# Prediction function — takes coded units, returns relative error
def predict(x1, x2, x3):
    v = np.array([1, x1, x2, x3, x1**2, x2**2, x3**2, x1 * x2, x1 * x3, x2 * x3])
    return np.exp(beta @ v)


# Recompute stationary point so this step is self-contained
b0, b1, b2, b3, b4, b5, b6, b7, b8, b9 = beta
B = np.array([[2 * b4, b7, b8], [b7, 2 * b5, b9], [b8, b9, 2 * b6]])
b_linear = np.array([b1, b2, b3])
x_stat = np.linalg.solve(B, -b_linear)
xs = x_stat

# Extend grid slightly beyond [-1,1] so boundary dots are not clipped
pad = 0.12
grid = np.linspace(-1 - pad, 1 + pad, 120)
g1, g2 = np.meshgrid(grid, grid)

panels = [
    (
        "$N$ (shots)",
        "$n_q$ (qubits)",
        0,
        1,
        2,
        xs[2],
        ["20k", "50k", "80k"],
        ["6", "8", "10"],
    ),
    (
        "$N$ (shots)",
        "$n_\\mathrm{seg}$ density $r$",
        0,
        2,
        1,
        xs[1],
        ["20k", "50k", "80k"],
        ["low", "mid", "high"],
    ),
    (
        "$n_q$ (qubits)",
        "$n_\\mathrm{seg}$ density $r$",
        1,
        2,
        0,
        xs[0],
        ["6", "8", "10"],
        ["low", "mid", "high"],
    ),
]

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
fig.suptitle(
    r"RSM: Predicted $\varepsilon_\mathrm{rel}(\mathrm{TVaR}_{0.99})$"
    "\n(third factor held at stationary point value)",
    fontsize=12,
    fontweight="bold",
    y=1.02,
)

levels = np.linspace(0, 1.5, 25)
levels_cs = np.array([0.05, 0.10, 0.20, 0.40, 0.80, 1.50])

for ax, (xlabel, ylabel, fi, fj, fk, fk_val, x_ticks, y_ticks) in zip(axes, panels):

    # Evaluate predicted surface over the extended grid
    Z = np.zeros_like(g1)
    for i in range(grid.size):
        for j in range(grid.size):
            coords = [0.0, 0.0, 0.0]
            coords[fi] = g1[i, j]
            coords[fj] = g2[i, j]
            coords[fk] = fk_val
            Z[i, j] = predict(*coords)

    # Filled contour
    cf = ax.contourf(g1, g2, Z, levels=levels, cmap="RdYlGn_r", extend="max")

    # Labeled contour lines
    cs = ax.contour(
        g1, g2, Z, levels=levels_cs, colors="white", linewidths=0.9, alpha=0.75
    )
    ax.clabel(cs, fmt="%.2f", fontsize=7.5, colors="white", inline=True)

    # Colorbar
    cb = plt.colorbar(cf, ax=ax, shrink=0.88, pad=0.02)
    cb.set_label("Rel. error", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    # Design point locations — plotted first so star renders on top
    for _, row in summary.iterrows():
        coords_row = [row.x1, row.x2, row.x3]
        ax.scatter(
            coords_row[fi],
            coords_row[fj],
            marker="o",
            s=45,
            color="black",
            edgecolors="white",
            linewidths=0.5,
            alpha=0.75,
            zorder=9,
        )

    # Stationary point star
    ax.scatter(
        [xs[fi]],
        [xs[fj]],
        marker="*",
        s=280,
        color="white",
        edgecolors="black",
        linewidths=0.8,
        zorder=10,
        label=f"Optimum ({xs[fi]:.2f}, {xs[fj]:.2f})",
    )

    # Dashed boundary box showing the design region [-1, 1]^2
    rect = plt.Rectangle(
        (-1, -1),
        2,
        2,
        linewidth=1.2,
        edgecolor="white",
        facecolor="none",
        linestyle="--",
        alpha=0.6,
        zorder=8,
    )
    ax.add_patch(rect)

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xlim(-1 - pad, 1 + pad)
    ax.set_ylim(-1 - pad, 1 + pad)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xticklabels(x_ticks, fontsize=9)
    ax.set_yticklabels(y_ticks, fontsize=9)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.7, handletextpad=0.3)

    held_names = ["$N$", "$n_q$", "$r$"]
    held_vals = [
        f"{50000 + 30000*xs[0]:,.0f}",
        f"{8 + 2*xs[1]:.2f}",
        f"{0.5 + 0.5*xs[2]:.3f}",
    ]
    ax.set_title(
        f"held: {held_names[fk]} = {held_vals[fk]}", fontsize=9, style="italic", pad=6
    )

sns.despine(fig=fig, left=False, bottom=False)
fig.tight_layout()
fig.savefig("rsm_surface_final.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved rsm_surface_final.png")
