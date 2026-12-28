"""Task 2 - Custom thresholding transformer used in a Pipeline before PCA."""
from lab5_common import *
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted, validate_data


class PixelThresholder(TransformerMixin, BaseEstimator):
    """Turn every pixel into 0 or 1: 1 if pixel > threshold, else 0."""

    def __init__(self, threshold=127):
        self.threshold = threshold        # only store it (sklearn rule)

    def fit(self, X, y=None):
        X = validate_data(self, X)        # checks shape, sets n_features_in_
        self.is_fitted_ = True            # nothing to learn from the data
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return (X > self.threshold).astype(np.float32)


def make_pipeline(threshold=127):
    return Pipeline([
        ("threshold", PixelThresholder(threshold)),        # custom step
        ("pca", PCA(n_components=50, random_state=SEED)),  # 784 -> 50
        ("clf", LogisticRegression(max_iter=2000)),
    ])


if __name__ == "__main__":
    x, y, xt, yt = load_dataset("mnist")
    x, y = stratified_subset(x, y, 10000)
    X, Xt = x.reshape(len(x), -1), xt.reshape(len(xt), -1)
    print("Input X:", X.shape, X.dtype, "| unique pixel values:",
          len(np.unique(X)))

    # Check the transformer alone
    B = PixelThresholder(127).fit_transform(X)
    print("Output :", B.shape, B.dtype, "| unique pixel values:",
          np.unique(B))
    print("Row of pixels before:", x[0, 14, 8:18])
    print("Row of pixels after :", B[0].reshape(28, 28)[14, 8:18].astype(int))
    print("clone() works:", clone(PixelThresholder(90)))

    # Full pipeline
    pipe = make_pipeline().fit(X, y)
    print("\nPipeline steps:", " -> ".join(pipe.named_steps))
    for name, step in pipe.steps:
        print(f"  {name:<10} {step}")
    acc = pipe.score(Xt, yt)
    print("Variance kept by 50 PCs: "
          f"{pipe['pca'].explained_variance_ratio_.sum():.4f}")

    # Same pipeline without the custom step, for reference (0-1 scaling)
    base = Pipeline(make_pipeline().steps[1:]).fit(X / 255.0, y)
    base_acc = base.score(Xt / 255.0, yt)

    # The threshold is now a tunable hyperparameter
    levels = [0, 30, 60, 90, 127, 160, 190, 220]
    gs = GridSearchCV(make_pipeline(), {"threshold__threshold": levels},
                      cv=5, n_jobs=-1).fit(X, y)
    print("\nThreshold search (5-fold cross-validation):")
    for t, m, s in zip(levels, gs.cv_results_["mean_test_score"],
                       gs.cv_results_["std_test_score"]):
        print(f"  threshold={t:<4} CV accuracy = {m:.4f} +/- {s:.4f}")
    print("Best threshold:", gs.best_params_["threshold__threshold"])
    print(f"\nTest accuracy, no thresholding      : {base_acc:.4f}")
    print(f"Test accuracy, threshold=127        : {acc:.4f}")
    print(f"Test accuracy, best threshold       : {gs.score(Xt, yt):.4f}")

    # Figure: digits before and after
    fig, axes = plt.subplots(2, 8, figsize=(9, 2.6))
    for i in range(8):
        axes[0, i].imshow(x[i], cmap="gray")
        axes[1, i].imshow(B[i].reshape(28, 28), cmap="gray")
    for a in axes.flat:
        a.set(xticks=[], yticks=[]); a.grid(False)
    axes[0, 0].set_ylabel("Raw\n0-255")
    axes[1, 0].set_ylabel("Binary\n0 or 1")
    fig.tight_layout(); fig.savefig(OUT / "task2_before_after.png")

    # Figure: accuracy vs threshold
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    m = gs.cv_results_["mean_test_score"] * 100
    ax.plot(levels, m, "o-", color=BLUE, ms=7)
    ax.annotate(f"best: {levels[gs.best_index_]} ({m.max():.2f}%)",
                (levels[gs.best_index_], m.max()), xytext=(6, 9),
                textcoords="offset points")
    ax.margins(y=.2)
    ax.set(xlabel="Threshold (pixel value)", ylabel="CV accuracy (%)",
           title="Pipeline accuracy against the threshold")
    fig.savefig(OUT / "task2_threshold_search.png")
