"""Task 4 - PCA vs. TruncatedSVD: 2D projections of the MNIST digits."""
from lab5_common import *
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

x, y, _, _ = load_dataset("mnist")
x, y = stratified_subset(x, y, 10000)
X = x.reshape(len(x), -1) / 255.0
print("Input:", X.shape)

reducers = {"PCA": PCA(n_components=2, random_state=SEED),
            "TruncatedSVD": TruncatedSVD(n_components=2, random_state=SEED)}
Z, scores = {}, {}
for name, r in reducers.items():
    Z[name] = r.fit_transform(X)
    scores[name] = {
        "Silhouette (higher better)": silhouette_score(Z[name], y),
        "Davies-Bouldin (lower better)": davies_bouldin_score(Z[name], y),
        "Calinski-Harabasz (higher better)":
            calinski_harabasz_score(Z[name], y),
        "15-NN accuracy in 2D (higher better)": cross_val_score(
            KNeighborsClassifier(15), Z[name], y, cv=5).mean(),
        "Variance explained": r.explained_variance_ratio_.sum()}

print(f"\n{'Metric':<38}{'PCA':>12}{'TruncatedSVD':>15}{'better':>15}")
wins = {"PCA": 0, "TruncatedSVD": 0}
for m in scores["PCA"]:
    a, b = scores["PCA"][m], scores["TruncatedSVD"][m]
    w = "PCA" if (a < b if "lower" in m else a > b) else "TruncatedSVD"
    wins[w] += m != "Variance explained"
    print(f"{m:<38}{a:>12.4f}{b:>15.4f}{w:>15}")

# Silhouette is the deciding metric; the others are supporting evidence.
key = "Silhouette (higher better)"
winner = max(scores, key=lambda n: scores[n][key])
print(f"\nSeparation metrics won: {wins}")
print(f">>> {winner} preserves better cluster separation "
      f"(silhouette {scores[winner][key]:.4f} vs. "
      f"{min(s[key] for s in scores.values()):.4f})")

# Why they differ: SVD does not subtract the mean image
mean = X.mean(0)
cos = abs(reducers["TruncatedSVD"].components_[0] @ mean
          / np.linalg.norm(mean))
print(f"\nCosine similarity of SVD component 1 and the mean image: {cos:.4f}")
Zc = TruncatedSVD(2, random_state=SEED).fit_transform(X - mean)
diff = np.abs(np.abs(Zc) - np.abs(Z["PCA"])).max()
print(f"After centring X by hand, max |SVD - PCA| difference: {diff:.2e}")

# Side-by-side scatter plots; each point is drawn as its own digit
colors = ["#257de0", "#f47230", "#00b894", "#c98a00", "#d9508a",
          "#008a17", "#6a4ce2", "#ec4647", "#555555", "#0e3d7e"]
show = np.random.default_rng(SEED).permutation(len(X))[:2500]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
for ax, (name, P) in zip(axes, Z.items()):
    for d in range(10):
        s = show[y[show] == d]
        ax.scatter(P[s, 0], P[s, 1], marker=f"${d}$", s=30, lw=0,
                   color=colors[d], alpha=.65)
    # Class medians; nudge overlapping labels apart so all ten are readable
    med = np.array([np.median(P[y == d], axis=0) for d in range(10)])
    lab, span = med.copy(), np.ptp(P[show], axis=0)
    for _ in range(200):
        for i in range(10):
            for j in range(10):
                gap = (lab[i] - lab[j]) / span
                dist = np.hypot(*gap)
                if i != j and dist < .06:
                    lab[i] += .004 * span * gap / max(dist, 1e-6)
    for d in range(10):
        ax.plot(*zip(med[d], lab[d]), color=colors[d], lw=1)
        ax.text(*lab[d], str(d), fontsize=11, weight="bold", ha="center",
                va="center", color="white",
                bbox=dict(boxstyle="circle,pad=.2", fc=colors[d], ec="white"))
    ax.set(xlabel="Component 1", ylabel="Component 2",
           title=f"{name}   (silhouette = {scores[name][key]:.4f})")
fig.tight_layout(); fig.savefig(OUT / "task4_scatter.png")

# Mean image and the two components of each method
fig, axes = plt.subplots(1, 5, figsize=(9, 2.2))
panels = [("Mean image", mean)] + [
    (f"{n} comp. {i + 1}", r.components_[i])
    for n, r in reducers.items() for i in (0, 1)]
for ax, (t, v) in zip(axes, panels):
    m = np.abs(v).max()
    ax.imshow(v.reshape(28, 28), cmap="RdBu_r", vmin=-m, vmax=m)
    ax.set(xticks=[], yticks=[]); ax.set_title(t, fontsize=9); ax.grid(False)
fig.tight_layout(); fig.savefig(OUT / "task4_components.png")
