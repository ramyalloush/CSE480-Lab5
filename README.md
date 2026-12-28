# CSE480 Lab 5

1. `pip install -r requirements.txt`
2. Run any task, e.g. `python task1_compare_models.py`
3. Figures are saved in `outputs/`; tables are printed to the console.

MNIST and CIFAR-10 download automatically through Keras on first use.
Task 1 is the slowest (about 15 minutes on a 2-core CPU, mostly the SVM).
To speed it up, lower 10000 in `stratified_subset(x, y, 10000)`.
`task6_seed_check.py` is an extra check that supports the Task 6 discussion.
