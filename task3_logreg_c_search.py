"""Task 3 - Grid search over C for Logistic Regression."""
from lab5_common import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

x, y, xt, yt = load_dataset("mnist")
x, y = stratified_subset(x, y, 3000)          # small set: overfitting shows
X = x.reshape(len(x), -1) / 255.0
Xt = xt.reshape(len(xt), -1) / 255.0
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
print("Input:", X.shape, "| 5-fold cross-validation")


def search(C_values):
    gs = GridSearchCV(LogisticRegression(max_iter=5000), {"C": C_values},
                      cv=cv, scoring="accuracy", return_train_score=True,
                      n_jobs=-1)
    return gs.fit(X, y)


# Step 1: coarse grid, one point per half decade
coarse = search(np.logspace(-5, 3, 17))
# Step 2: fine grid around the coarse optimum
c0 = np.log10(coarse.best_params_["C"])
fine = search(np.logspace(c0 - 0.5, c0 + 0.5, 11))

# Merge both grids and sort by C
C, tr, va, sd = [np.concatenate([a, b]) for a, b in zip(*[
    (g.cv_results_["param_C"].data.astype(float),
     g.cv_results_["mean_train_score"], g.cv_results_["mean_test_score"],
     g.cv_results_["std_test_score"]) for g in (coarse, fine)])]
_, keep = np.unique(np.round(np.log10(C), 6), return_index=True)
C, tr, va, sd = C[keep], tr[keep], va[keep], sd[keep]
best = int(np.argmax(va))

print(f"\n{'C':>10} {'train':>8} {'valid.':>8} {'gap':>8}   region")
for i in range(len(C)):
    region = ("<-- TRANSITION" if i == best else
              "underfitting side" if i < best else "overfitting side")
    print(f"{C[i]:>10.5f} {tr[i]:>8.4f} {va[i]:>8.4f} {tr[i]-va[i]:>8.4f}"
          f"   {region}")

final = LogisticRegression(C=C[best], max_iter=5000).fit(X, y)
print(f"\nTransition point: C = {C[best]:.5f}")
print(f"  training accuracy   = {tr[best]:.4f}")
print(f"  validation accuracy = {va[best]:.4f} +/- {sd[best]:.4f}")
se = sd[best] / np.sqrt(5)
flat = C[va >= va[best] - se]
print(f"  C values within one standard error: {flat[0]:.5f} to "
      f"{flat[-1]:.5f}")
print(f"  test accuracy (10,000 unseen images) = {final.score(Xt, yt):.4f}")

fig, (ax, zoom) = plt.subplots(1, 2, figsize=(10, 4.1), width_ratios=[3, 2])
for a in (ax, zoom):
    a.axvspan(C[0], C[best], color="#f3f6fb", lw=0)
    a.axvspan(C[best], C[-1], color="#fdf4ee", lw=0)
    a.plot(C, tr * 100, "o-", color=BLUE, ms=5, label="Training accuracy")
    a.plot(C, va * 100, "s-", color=ORANGE, ms=5,
           label="Validation accuracy")
    a.axvline(C[best], color="#333333", ls="--", lw=1.2)
    a.set(xscale="log", xlabel="C (log scale)", ylabel="Accuracy (%)")
ax.fill_between(C, (va - sd) * 100, (va + sd) * 100, color=ORANGE, alpha=.18,
                lw=0, label="Validation +/- 1 std")
lo = va.min() * 100
ax.text(C[1], lo + 1, "UNDERFITTING", color="#666666", weight="bold")
ax.text(C[-2], lo + 1, "OVERFITTING", color="#666666", weight="bold",
        ha="right")
ax.set(xlim=(C[0], C[-1]), title="Training vs. validation accuracy")
ax.legend(loc="center right")
near = va[(C >= 1e-2) & (C <= 10)] * 100
zoom.set(xlim=(1e-2, 10), ylim=(near.min() - .3, near.max() + 1.2),
         title="Zoom on the validation peak")
zoom.annotate(f"Transition: C = {C[best]:.4f}\nvalidation {va[best]*100:.2f}%",
              (C[best], va[best] * 100), xytext=(12, 22),
              textcoords="offset points",
              arrowprops=dict(arrowstyle="->", color="#333333"))
fig.tight_layout(); fig.savefig(OUT / "task3_c_curve.png")

# What C does to the learned weights (digit 0)
fig, axes = plt.subplots(1, 3, figsize=(8, 2.7))
for ax, c, t in zip(axes, (C[0], C[best], C[-1]),
                    ("underfit", "transition", "overfit")):
    w = LogisticRegression(C=c, max_iter=5000).fit(X, y).coef_[0]
    m = np.abs(w).max()
    im = ax.imshow(w.reshape(28, 28), cmap="RdBu_r", vmin=-m, vmax=m)
    ax.set(xticks=[], yticks=[], title=f"C = {c:.3g} ({t})"); ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=.8)
fig.tight_layout(); fig.savefig(OUT / "task3_weights.png")
