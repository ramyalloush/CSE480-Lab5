"""Task 1 - Compare flattened+SVM, flattened+Random Forest and a CNN."""
import time
from lab5_common import *
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from tensorflow import keras
from tensorflow.keras import layers


def compare_models(x_train, y_train, x_test, y_test, epochs=20, seed=SEED):
    """Take RAW images and labels, return a table of test accuracies.

    Images may be grayscale (N,H,W) or colour (N,H,W,C) with 0-255 pixels.
    Labels may be shaped (N,) or (N,1). Reshaping and scaling happen here.
    """
    # ---- 1. Internal preprocessing -------------------------------------
    enc = LabelEncoder()
    y_tr = enc.fit_transform(np.ravel(y_train))       # (N,1) -> (N,)
    y_te = enc.transform(np.ravel(y_test))
    x_tr = x_train.astype("float32") / 255.0          # 0..255 -> 0..1
    x_te = x_test.astype("float32") / 255.0
    if x_tr.ndim == 3:                                # grayscale: add channel
        x_tr, x_te = x_tr[..., None], x_te[..., None]
    flat_tr = x_tr.reshape(len(x_tr), -1)             # one row per image
    flat_te = x_te.reshape(len(x_te), -1)
    print(f"CNN input  : train {x_tr.shape}  test {x_te.shape}")
    print(f"Flat input : train {flat_tr.shape}  test {flat_te.shape}")
    print(f"Pixel range: {x_tr.min():.1f} to {x_tr.max():.1f}\n")
    rows = []

    def record(name, fit, score):
        t0 = time.perf_counter(); fit()
        t1 = time.perf_counter(); tr, te = score()
        rows.append({"Approach": name, "Train accuracy": tr,
                     "Test accuracy": te, "Training time (s)": t1 - t0})
        print(f"{name:<24} test accuracy = {te:.4f}  ({t1 - t0:.1f} s)")

    # ---- 2. Flattened image + SVM --------------------------------------
    svm = SVC(kernel="rbf", C=10, gamma="scale", cache_size=2000)
    record("Flattened + SVM", lambda: svm.fit(flat_tr, y_tr),
           lambda: (svm.score(flat_tr[:2000], y_tr[:2000]),
                    svm.score(flat_te, y_te)))

    # ---- 3. Flattened image + Random Forest ----------------------------
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                random_state=seed)
    record("Flattened + RandomForest", lambda: rf.fit(flat_tr, y_tr),
           lambda: (rf.score(flat_tr, y_tr), rf.score(flat_te, y_te)))

    # ---- 4. CNN on the unflattened image -------------------------------
    keras.utils.set_random_seed(seed)
    cnn = keras.Sequential([
        layers.Input(x_tr.shape[1:]),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(len(enc.classes_), activation="softmax"),
    ])
    cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                metrics=["accuracy"])
    record("CNN", lambda: cnn.fit(x_tr, y_tr, epochs=epochs,
                                  batch_size=64, verbose=0),
           lambda: (cnn.evaluate(x_tr, y_tr, verbose=0)[1],
                    cnn.evaluate(x_te, y_te, verbose=0)[1]))
    compare_models.cnn = cnn                          # kept for the figures
    return pd.DataFrame(rows).set_index("Approach")


if __name__ == "__main__":
    # Input 1: CIFAR-10 (colour). SVM cost grows ~N^2, so N is limited.
    x, y, xt, yt = load_dataset("cifar10")
    x, y = stratified_subset(x, y, 10000)
    print("=== CIFAR-10: raw input", x.shape, x.dtype, "labels", y.shape)
    table = compare_models(x, y, xt, yt)
    print("\n" + table.round(4).to_string())
    table.to_csv(OUT / "task1_cifar10.csv")
    cnn = compare_models.cnn

    # Input 2: MNIST (grayscale) - same function, no changes needed.
    a, b, at, bt = load_dataset("mnist")
    a, b = stratified_subset(a, b, 5000)
    print("\n=== MNIST: raw input", a.shape, a.dtype, "labels", b.shape)
    table2 = compare_models(a, b, at, bt)
    print("\n" + table2.round(4).to_string())
    table2.to_csv(OUT / "task1_mnist.csv")

    # Figure: accuracy bars
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharex=True)
    for ax, t, title in zip(axes, (table, table2),
                            ("CIFAR-10 (10,000 training images)",
                             "MNIST (5,000 training images)")):
        t = t.iloc[::-1]
        bars = ax.barh(t.index, t["Test accuracy"] * 100, height=.55,
                       color=BLUE)
        ax.bar_label(bars, fmt="%.1f%%", padding=4)
        ax.axvline(10, color="#666666", lw=1, ls="--")
        ax.set(xlim=(0, 114), xlabel="Test accuracy (%)", title=title)
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    fig.text(.5, -.12, "Dashed line = 10%, the score of random guessing",
             ha="center", color="#666666", fontsize=9)
    fig.savefig(OUT / "task1_accuracy.png")

    # Figure: sample inputs with CNN predictions
    prob = cnn.predict(xt[:12] / 255.0, verbose=0)
    fig, axes = plt.subplots(2, 6, figsize=(9, 3.6))
    for i, ax in enumerate(axes.flat):
        true, pred = int(yt[i, 0]), int(prob[i].argmax())
        ax.imshow(xt[i], interpolation="nearest"); ax.axis("off")
        ax.set_title(f"true: {CIFAR_CLASSES[true]}\npred: "
                     f"{CIFAR_CLASSES[pred]} {'OK' if true == pred else 'X'}",
                     fontsize=8.5, fontweight="normal")
    fig.tight_layout(); fig.savefig(OUT / "task1_predictions.png")

    # Figure: flattening vs convolution on one image
    img = xt[np.flatnonzero(yt.ravel() == 7)[0]]      # a horse
    first = keras.Model(cnn.inputs, cnn.layers[0].output)
    maps = first.predict(img[None] / 255.0, verbose=0)[0]
    best = np.argsort(maps.std((0, 1)))[::-1][:4]
    fig = plt.figure(figsize=(9, 2.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, .16], hspace=.45)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(img); ax.axis("off")
    ax.set_title("Input 32x32x3", fontsize=9)
    for k, m in enumerate(best):
        ax = fig.add_subplot(gs[0, k + 1]); ax.axis("off")
        ax.imshow(maps[..., m], cmap="gray")
        ax.set_title(f"Feature map {k + 1}", fontsize=9)
    ax = fig.add_subplot(gs[1, :]); ax.set_yticks([]); ax.grid(False)
    ax.imshow(img.reshape(1, -1), aspect="auto", cmap="gray")
    ax.set_title("The same image flattened to 3,072 numbers "
                 "(what the SVM and Random Forest receive)", fontsize=9)
    fig.savefig(OUT / "task1_flatten_vs_conv.png")
