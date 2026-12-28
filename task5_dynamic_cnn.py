"""Task 5 - Build a CNN from a list of filter sizes and compare depths."""
import time
from lab5_common import *
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn(filters, input_shape=(32, 32, 3), num_classes=10,
              learning_rate=1e-3):
    """Return a compiled CNN with one Conv+Pool block per list entry."""
    if not filters:
        raise ValueError("filters needs at least one entry")
    model = keras.Sequential(name="cnn_" + "_".join(map(str, filters)))
    model.add(layers.Input(input_shape))
    for f in filters:
        model.add(layers.Conv2D(f, 3, padding="same", activation="relu"))
        model.add(layers.MaxPooling2D(2))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(num_classes, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


if __name__ == "__main__":
    x, y, xt, yt = load_dataset("cifar10")
    x, y = stratified_subset(x, y, 20000)
    x, xt = x.astype("float32") / 255, xt.astype("float32") / 255
    print("Input: train", x.shape, "test", xt.shape)
    EPOCHS = 10

    # Warm-up run so TensorFlow start-up cost is not charged to config 1
    build_cnn([8]).fit(x[:640], y[:640], epochs=1, batch_size=64, verbose=0)

    configs = [[16], [16, 32], [16, 32, 64]]
    results = []
    for filters in configs:
        keras.utils.set_random_seed(SEED)
        model = build_cnn(filters)
        if filters == configs[-1]:
            model.summary(line_length=66)
        t0 = time.perf_counter()
        h = model.fit(x, y, epochs=EPOCHS, batch_size=64, verbose=0)
        seconds = time.perf_counter() - t0
        acc = model.evaluate(xt, yt, verbose=0)[1]
        results.append((str(filters), len(filters), model.count_params(),
                        seconds, h.history["accuracy"][-1], acc))
        print(f"trained {filters}: {seconds:.1f} s, test accuracy {acc:.4f}")

    print(f"\n{'Filters':<14}{'Depth':>6}{'Parameters':>12}{'Time (s)':>10}"
          f"{'Train acc':>11}{'Test acc':>10}")
    for r in results:
        print(f"{r[0]:<14}{r[1]:>6}{r[2]:>12,}{r[3]:>10.1f}{r[4]:>11.4f}"
              f"{r[5]:>10.4f}")

    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    t, a = [r[3] for r in results], [r[5] * 100 for r in results]
    ax.plot(t, a, "-", color="#bbbbbb", lw=1.2)
    ax.scatter(t, a, s=90, color=BLUE, zorder=3)
    for r, tx, ay in zip(results, t, a):
        ax.annotate(f"{r[0]}\n{r[2]:,} parameters", (tx, ay), xytext=(-8, 7),
                    textcoords="offset points", ha="right", fontsize=9)
    ax.margins(x=.75, y=.3)
    ax.set(xlabel=f"Training time for {EPOCHS} epochs (s)",
           ylabel="Final test accuracy (%)",
           title="Training time vs. accuracy for three depths")
    fig.savefig(OUT / "task5_time_vs_accuracy.png")
