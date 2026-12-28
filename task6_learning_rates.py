"""Task 6 - Same CNN, four learning rates, four loss curves on one chart."""
from lab5_common import *
from tensorflow import keras
from task5_dynamic_cnn import build_cnn

x, y, xt, yt = load_dataset("cifar10")
x, y = stratified_subset(x, y, 20000)
x, xt = x.astype("float32") / 255, xt.astype("float32") / 255
EPOCHS = 15
RATES = [0.1, 0.01, 0.001, 0.0001]
FILTERS = [16, 32, 64]
print("Input: train", x.shape, "| CNN", FILTERS, "| Adam |", EPOCHS, "epochs")

history = {}
for lr in RATES:
    keras.utils.set_random_seed(SEED)      # same start weights and shuffling
    model = build_cnn(FILTERS, learning_rate=lr)
    w0 = float(np.abs(model.get_weights()[0]).sum())
    h = model.fit(x, y, epochs=EPOCHS, batch_size=64, verbose=0)
    acc = model.evaluate(xt, yt, verbose=0)[1]
    history[lr] = h.history["loss"], acc
    print(f"lr={lr:<7} start-weight check={w0:.4f}  "
          f"final loss={h.history['loss'][-1]:.4f}  test accuracy={acc:.4f}")

print("\nTraining loss per epoch")
print("epoch " + "".join(f"{'lr=' + str(lr):>12}" for lr in RATES))
for e in range(EPOCHS):
    print(f"{e + 1:>5} " + "".join(f"{history[lr][0][e]:>12.4f}"
                                   for lr in RATES))
print(f"\nLoss of random guessing over 10 classes: ln(10) = {np.log(10):.4f}")
print("Lowest final training loss: lr =",
      min(RATES, key=lambda r: history[r][0][-1]))
print("Highest test accuracy     : lr =",
      max(RATES, key=lambda r: history[r][1]))

fig, ax = plt.subplots(figsize=(8.2, 4.3))
ep = np.arange(1, EPOCHS + 1)
for lr, c, mk in zip(RATES, (BLUE, ORANGE, AQUA, YELLOW), "osD^"):
    loss = history[lr][0]
    ax.plot(ep, loss, marker=mk, ms=5, color=c, label=f"lr = {lr}")
ax.axhline(np.log(10), color="#666666", ls="--", lw=1)
ax.text(15, 2.5, "random guessing, ln(10) = 2.303", ha="right",
        color="#666666", fontsize=9)
ax.set(xlabel="Epoch", ylabel="Training loss (log scale)", xticks=ep,
       yscale="log", yticks=[.6, 1, 2, 4, 7], ylim=(.55, 7.5),
       yticklabels=["0.6", "1", "2", "4", "7"],
       title="Effect of the learning rate on convergence (same CNN, Adam)")
ax.minorticks_off()
ax.legend(loc="upper right")
fig.savefig(OUT / "task6_loss_curves.png")

# Concept figure: gradient descent on f(w) = w^2
fig, axes = plt.subplots(1, 3, figsize=(9, 2.5), sharey=True)
w = np.linspace(-2.6, 2.6, 200)
for ax, step, t in zip(axes, (0.03, 0.3, 1.05),
                       ("Too small: slow", "Suitable: converges",
                        "Too large: diverges")):
    p = [-1.8]
    for _ in range(7):
        p.append(p[-1] - step * 2 * p[-1])
    p = np.array(p)
    ax.plot(w, w ** 2, color="#bbbbbb")
    ax.plot(p, p ** 2, "o-", color=BLUE, ms=5, lw=1)
    ax.set(title=t, xlabel="weight w", ylim=(-.4, 7), xlim=(-2.7, 2.7))
axes[0].set_ylabel("loss")
fig.tight_layout(); fig.savefig(OUT / "task6_step_size.png")
