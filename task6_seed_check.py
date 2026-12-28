"""Extra check for Task 6 - is the lr=0.01 result stable across seeds?"""
from lab5_common import *
from tensorflow import keras
from task5_dynamic_cnn import build_cnn

x, y, xt, yt = load_dataset("cifar10")
x, y = stratified_subset(x, y, 20000)
x, xt = x.astype("float32") / 255, xt.astype("float32") / 255
for s in (1, 2, 3):
    keras.utils.set_random_seed(s)
    m = build_cnn([16, 32, 64], learning_rate=.01)
    h = m.fit(x, y, epochs=6, batch_size=64, verbose=0).history["loss"]
    print("seed", s, "lr .01", np.round(h, 3),
          m.evaluate(xt, yt, verbose=0)[1], flush=True)
