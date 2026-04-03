"""
DNN assignment: Fashion-MNIST with Keras.
Sections: (1.1) sigmoid/tanh/ReLU + vanishing gradients, (1.2) ReLU variants, (2.1) depth.
Extra visualizations: TensorBoard, confusion matrix, sample predictions,
weight histograms, activation function plots.

Backend: uses TensorFlow if installed (Python 3.10-3.12); otherwise Keras 3 + PyTorch.
"""
from __future__ import annotations

import gzip
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --- Keras backend: TF preferred, else torch ---
_BACKEND: str
try:
    import tensorflow as tf

    from tensorflow import keras
    from tensorflow.keras import layers

    _BACKEND = "tensorflow"
except ImportError:
    os.environ["KERAS_BACKEND"] = "torch"
    import torch

    import keras
    from keras import layers

    _BACKEND = "torch"

# Reproducibility
SEED = 42
np.random.seed(SEED)
if _BACKEND == "tensorflow":
    tf.random.set_seed(SEED)
else:
    import torch as _torch
    _torch.manual_seed(SEED)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
LOG_DIR = os.path.join(SCRIPT_DIR, "tb_logs")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

IMG_ROWS, IMG_COLS = 28, 28
NUM_CLASSES = 10
INPUT_DIM = IMG_ROWS * IMG_COLS
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


# ===================================================================
# Data
# ===================================================================
def _fashion_mnist_cache_dir() -> str:
    root = os.environ.get("KERAS_HOME", os.path.join(os.path.expanduser("~"), ".keras"))
    return os.path.join(root, "datasets", "fashion-mnist")


def _clear_fashion_mnist_cache() -> None:
    d = _fashion_mnist_cache_dir()
    if not os.path.isdir(d):
        return
    for fn in os.listdir(d):
        if fn.endswith(".gz"):
            try:
                os.remove(os.path.join(d, fn))
            except OSError:
                pass


def load_data():
    for attempt in range(2):
        try:
            (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
            x_train = x_train.reshape(-1, INPUT_DIM).astype("float32") / 255.0
            x_test = x_test.reshape(-1, INPUT_DIM).astype("float32") / 255.0
            return (x_train, y_train), (x_test, y_test)
        except (EOFError, OSError, gzip.BadGzipFile):
            if attempt == 0:
                print(
                    "Fashion-MNIST cache corrupt; clearing and re-downloading...\n",
                    file=sys.stderr,
                )
                _clear_fashion_mnist_cache()
            else:
                raise


def load_data_2d():
    """Return images in original 28x28 shape (for sample-predictions plot)."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    return (x_train, y_train), (x_test, y_test)


# ===================================================================
# Model builders
# ===================================================================
def build_mlp_classic(
    num_hidden_layers: int,
    hidden_units: int,
    hidden_activation: str,
    input_dim: int = INPUT_DIM,
    num_classes: int = NUM_CLASSES,
) -> keras.Model:
    model = keras.Sequential(name=f"mlp_{hidden_activation}_{num_hidden_layers}L")
    model.add(layers.Input(shape=(input_dim,)))
    for _ in range(num_hidden_layers):
        model.add(layers.Dense(hidden_units, activation=hidden_activation))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model


def build_mlp_relu_variant(
    num_hidden_layers: int,
    hidden_units: int,
    variant: str,
    input_dim: int = INPUT_DIM,
    num_classes: int = NUM_CLASSES,
) -> keras.Model:
    model = keras.Sequential(name=f"mlp_{variant}_{num_hidden_layers}L")
    model.add(layers.Input(shape=(input_dim,)))
    for _ in range(num_hidden_layers):
        model.add(layers.Dense(hidden_units))
        if variant == "relu":
            model.add(layers.ReLU())
        elif variant == "leaky_relu":
            model.add(layers.LeakyReLU(negative_slope=0.01))
        elif variant == "prelu":
            model.add(layers.PReLU())
        else:
            raise ValueError(variant)
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model


# ===================================================================
# Training (with TensorBoard callback)
# ===================================================================
class _TBLogger(keras.callbacks.Callback):
    """Lightweight TensorBoard logger that works with any Keras backend."""

    def __init__(self, log_dir: str):
        super().__init__()
        from torch.utils.tensorboard import SummaryWriter
        self._writer = SummaryWriter(log_dir=log_dir)

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        for k, v in logs.items():
            tag = k.replace("val_", "val/") if k.startswith("val_") else f"train/{k}"
            self._writer.add_scalar(tag, v, epoch)
        self._writer.flush()

    def on_train_end(self, logs=None):
        self._writer.close()


def train_model(
    model: keras.Model,
    x_train,
    y_train,
    x_val,
    y_val,
    epochs: int = 25,
    batch_size: int = 128,
    verbose: int = 0,
    tb_tag: str | None = None,
):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    callbacks = []
    if tb_tag is not None:
        try:
            callbacks.append(_TBLogger(os.path.join(LOG_DIR, tb_tag)))
        except ImportError:
            pass
    return model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
        callbacks=callbacks,
    )


# ===================================================================
# Gradient computation
# ===================================================================
def compute_delta_norms(model: keras.Model, x_batch, y_batch,
                        num_hidden: int, activation_name: str):
    """RMS of δ = ∂L/∂z (pre-activation gradient) at each hidden layer.

    This is the textbook quantity for vanishing gradients:
    δ shrinks toward earlier layers for sigmoid/tanh but stays
    relatively stable for ReLU.
    """
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(np.asarray(x_batch), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(y_batch), dtype=torch.long)

    tw = model.trainable_weights
    layer_params = []
    idx = 0
    for _ in range(num_hidden + 1):
        W_raw = getattr(tw[idx], "value", tw[idx])
        b_raw = getattr(tw[idx + 1], "value", tw[idx + 1])
        W_np = np.asarray(W_raw.detach() if hasattr(W_raw, "detach") else W_raw)
        b_np = np.asarray(b_raw.detach() if hasattr(b_raw, "detach") else b_raw)
        W = torch.tensor(W_np.copy(), dtype=torch.float32, requires_grad=True)
        b = torch.tensor(b_np.copy(), dtype=torch.float32, requires_grad=True)
        layer_params.append((W, b))
        idx += 2

    act_fn = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": F.relu}
    apply_act = act_fn.get(activation_name, F.relu)

    h = x
    pre_acts = []
    for i in range(num_hidden):
        W, b = layer_params[i]
        z = h @ W + b
        z.retain_grad()
        pre_acts.append(z)
        h = apply_act(z)

    W_out, b_out = layer_params[num_hidden]
    logits = h @ W_out + b_out
    loss = F.cross_entropy(logits, y)
    loss.backward()

    delta_rms = []
    for z in pre_acts:
        g = z.grad
        delta_rms.append(float(torch.sqrt(torch.mean(g ** 2))))
    return delta_rms


# ===================================================================
# Visualization helpers
# ===================================================================
def plot_histories(histories: dict, title: str, filename: str, metric: str = "accuracy"):
    val_key = "val_accuracy" if metric == "accuracy" else "val_loss"
    train_key = "accuracy" if metric == "accuracy" else "loss"
    y_val_lab = "Validation accuracy" if metric == "accuracy" else "Validation loss"
    y_tr_lab = "Training accuracy" if metric == "accuracy" else "Training loss"
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    for name, h in histories.items():
        plt.plot(h.history[val_key], label=name)
    plt.xlabel("Epoch")
    plt.ylabel(y_val_lab)
    plt.title(title + " — validation")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    for name, h in histories.items():
        plt.plot(h.history[train_key], label=name)
    plt.xlabel("Epoch")
    plt.ylabel(y_tr_lab)
    plt.title(title + " — training")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()


def plot_gradient_depth_bars(results: dict, filename: str, title: str):
    plt.figure(figsize=(9, 5))
    names = list(results.keys())
    n_layers = len(next(iter(results.values())))
    x = np.arange(n_layers)
    width = 0.25
    for i, name in enumerate(names):
        plt.bar(x + i * width, results[name], width, label=name)
    plt.xlabel("Hidden layer index (input → output)")
    plt.ylabel(r"$\delta$ RMS  =  $\sqrt{\mathrm{mean}(\partial L\,/\,\partial z)^2}$")
    plt.title(title)
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()


def plot_activation_functions(filename: str = "activation_functions.png"):
    """Plot shapes and derivatives of sigmoid, tanh, ReLU, Leaky ReLU, PReLU."""
    x = np.linspace(-5, 5, 500)
    alpha_prelu = 0.25

    acts = {
        "Sigmoid":    (1 / (1 + np.exp(-x)),              (1 / (1 + np.exp(-x))) * (1 - 1 / (1 + np.exp(-x)))),
        "Tanh":       (np.tanh(x),                        1 - np.tanh(x) ** 2),
        "ReLU":       (np.maximum(0, x),                  (x > 0).astype(float)),
        "Leaky ReLU": (np.where(x >= 0, x, 0.01 * x),    np.where(x >= 0, 1, 0.01)),
        "PReLU (α=0.25)": (np.where(x >= 0, x, alpha_prelu * x), np.where(x >= 0, 1, alpha_prelu)),
    }
    colors = ["#E74C3C", "#E67E22", "#2E86C1", "#27AE60", "#8E44AD"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (name, (y, dy)), c in zip(acts.items(), colors):
        axes[0].plot(x, y, label=name, color=c, linewidth=1.8)
        axes[1].plot(x, dy, label=name, color=c, linewidth=1.8)
    axes[0].set_title("Activation functions")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("f(x)")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)
    axes[0].axhline(0, color="k", lw=0.5); axes[0].axvline(0, color="k", lw=0.5)
    axes[1].set_title("Derivatives")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("f'(x)")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
    axes[1].axhline(0, color="k", lw=0.5); axes[1].axvline(0, color="k", lw=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()


def plot_confusion_matrix(model: keras.Model, x_test, y_test, title: str, filename: str):
    preds_prob = model.predict(x_test, verbose=0)
    if hasattr(preds_prob, "numpy"):
        preds_prob = preds_prob.numpy()
    y_pred = np.argmax(np.asarray(preds_prob), axis=1)
    y_true = np.asarray(y_test)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = LinearSegmentedColormap.from_list("", ["#ffffff", "#2E86C1", "#1B4F72"])
    im = ax.imshow(cm, cmap=cmap, interpolation="nearest")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    thresh = cm.max() / 2
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()


def plot_sample_predictions(model: keras.Model, x_test_flat, x_test_2d, y_test,
                            title: str, filename: str, n: int = 25):
    """Grid of sample images with true/predicted labels. Wrong predictions in red."""
    preds_prob = model.predict(x_test_flat[:n], verbose=0)
    if hasattr(preds_prob, "numpy"):
        preds_prob = preds_prob.numpy()
    y_pred = np.argmax(np.asarray(preds_prob), axis=1)

    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.6 * rows))
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off"); continue
        ax.imshow(x_test_2d[i], cmap="gray")
        true_lbl = CLASS_NAMES[y_test[i]]
        pred_lbl = CLASS_NAMES[y_pred[i]]
        correct = y_test[i] == y_pred[i]
        ax.set_title(f"T: {true_lbl}\nP: {pred_lbl}", fontsize=7,
                     color="green" if correct else "red")
        ax.axis("off")
    fig.suptitle(title, fontsize=12, y=1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()


def plot_weight_histograms(model: keras.Model, title: str, filename: str):
    """Histogram of weight values for each Dense layer."""
    dense_weights = []
    for w in model.trainable_weights:
        wname = getattr(w, "name", "") or getattr(w, "path", "")
        if "kernel" not in str(wname).lower():
            continue
        vals = w
        if hasattr(vals, "numpy"):
            vals = vals.numpy()
        elif hasattr(vals, "detach"):
            vals = vals.detach().cpu().numpy()
        else:
            vals = np.asarray(vals)
        dense_weights.append((str(wname), vals.flatten()))

    n = len(dense_weights)
    if n == 0:
        return
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3 * rows))
    if n == 1:
        axes = [axes]
    else:
        axes = list(np.array(axes).flat)
    for i, (name, vals) in enumerate(dense_weights):
        axes[i].hist(vals, bins=60, color="#2E86C1", alpha=0.8, edgecolor="white", linewidth=0.3)
        short = name.split("/")[-1] if "/" in name else name
        axes[i].set_title(f"Layer {i}: {short}", fontsize=8)
        axes[i].set_xlabel("Weight value", fontsize=7)
        axes[i].set_ylabel("Count", fontsize=7)
        axes[i].tick_params(labelsize=6)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()


# ===================================================================
# Main
# ===================================================================
def main():
    quick = "--quick" in sys.argv
    epochs_main = 3 if quick else 25
    epochs_depth = 2 if quick else 20
    if quick:
        print("Quick mode: fewer epochs (use full run for report figures).\n")
    print(f"Keras backend: {_BACKEND}")
    print(f"TensorBoard logs -> {LOG_DIR}\n")

    (x_train, y_train), (x_test, y_test) = load_data()
    (_, _), (x_test_2d, _) = load_data_2d()
    val_size = 10000
    x_val, y_val = x_train[:val_size], y_train[:val_size]
    x_train, y_train = x_train[val_size:], y_train[val_size:]

    DEPTH_VANISH = 6
    HIDDEN_UNITS = 128

    # --- Extra: activation function shape plots ---
    print("Plotting activation function shapes...")
    plot_activation_functions()

    # ----- 1.1: sigmoid, tanh, ReLU -----
    print("=== 1.1 Training: sigmoid, tanh, ReLU (deep MLP) ===")
    activations = ["sigmoid", "tanh", "relu"]
    histories_11 = {}
    models_11 = {}
    delta_by_layer_11 = {}

    for act in activations:
        print(f"  Training {act}...")
        m = build_mlp_classic(DEPTH_VANISH, HIDDEN_UNITS, act)
        h = train_model(m, x_train, y_train, x_val, y_val,
                        epochs=epochs_main, tb_tag=f"1.1_{act}")
        histories_11[act] = h
        models_11[act] = m
        delta_by_layer_11[act] = compute_delta_norms(
            m, x_train[:512], y_train[:512], DEPTH_VANISH, act)

    plot_histories(histories_11, "1.1 Activation comparison", "1_1_val_train_curves.png", "accuracy")
    plot_histories(histories_11, "1.1 Activation comparison", "1_1_val_train_loss.png", "loss")
    plot_gradient_depth_bars(
        delta_by_layer_11,
        "1_1_gradient_norms_by_layer.png",
        f"Pre-activation gradient ($\\delta$) per hidden layer (depth={DEPTH_VANISH})",
    )

    # --- Extra: confusion matrix for ReLU model ---
    print("  Generating confusion matrix (ReLU)...")
    plot_confusion_matrix(models_11["relu"], x_test, y_test,
                          "Confusion Matrix — ReLU (6 layers)", "1_1_confusion_matrix_relu.png")

    # --- Extra: sample predictions ---
    print("  Generating sample predictions (ReLU)...")
    plot_sample_predictions(models_11["relu"], x_test, x_test_2d, y_test,
                            "Sample Predictions — ReLU (6 layers)", "1_1_sample_predictions.png")

    # --- Extra: weight histograms ---
    for act in activations:
        plot_weight_histograms(models_11[act], f"Weight distributions — {act} (6L)",
                               f"1_1_weight_hist_{act}.png")

    # ----- 1.2: ReLU, Leaky ReLU, PReLU -----
    print("=== 1.2 Training: ReLU variants ===")
    variants = ["relu", "leaky_relu", "prelu"]
    histories_12 = {}
    models_12 = {}
    for v in variants:
        print(f"  Training {v}...")
        m = build_mlp_relu_variant(DEPTH_VANISH, HIDDEN_UNITS, v)
        h = train_model(m, x_train, y_train, x_val, y_val,
                        epochs=epochs_main, tb_tag=f"1.2_{v}")
        histories_12[v] = h
        models_12[v] = m

    plot_histories(histories_12, "1.2 ReLU variants", "1_2_relu_variants_accuracy.png", "accuracy")
    plot_histories(histories_12, "1.2 ReLU variants", "1_2_relu_variants_loss.png", "loss")

    # --- Extra: confusion matrices for each variant ---
    for v in variants:
        plot_confusion_matrix(models_12[v], x_test, y_test,
                              f"Confusion Matrix — {v}", f"1_2_confusion_{v}.png")

    print("\n--- Best validation accuracy (1.1) ---")
    for act in activations:
        best = max(histories_11[act].history["val_accuracy"])
        print(f"  {act}: {best:.4f}")
    print("--- Best validation accuracy (1.2) ---")
    for v in variants:
        best = max(histories_12[v].history["val_accuracy"])
        print(f"  {v}: {best:.4f}")

    # ----- 2.1: Depth -----
    print("=== 2.1 Training: different depths ===")
    depths = [2, 4, 8]
    depth_results = {"val_acc": [], "val_loss": [], "histories": {}}
    models_depth = {}
    for d in depths:
        print(f"  Training depth={d}...")
        m = build_mlp_classic(d, HIDDEN_UNITS, "relu")
        h = train_model(m, x_train, y_train, x_val, y_val,
                        epochs=epochs_depth, tb_tag=f"2.1_depth{d}")
        depth_results["histories"][d] = h
        models_depth[d] = m
        depth_results["val_acc"].append(max(h.history["val_accuracy"]))
        depth_results["val_loss"].append(min(h.history["val_loss"]))

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(depths, depth_results["val_acc"], "o-", linewidth=2, markersize=8, color="#2E86C1")
    plt.xlabel("Number of hidden layers")
    plt.ylabel("Best validation accuracy")
    plt.title("2.1 Accuracy vs depth (ReLU)")
    plt.grid(True, alpha=0.3); plt.xticks(depths)
    plt.subplot(1, 2, 2)
    plt.plot(depths, depth_results["val_loss"], "s-", color="#E74C3C", linewidth=2, markersize=8)
    plt.xlabel("Number of hidden layers")
    plt.ylabel("Min validation loss")
    plt.title("2.1 Loss vs depth")
    plt.grid(True, alpha=0.3); plt.xticks(depths)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_1_depth_vs_performance.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    for d in depths:
        plt.plot(depth_results["histories"][d].history["val_accuracy"], label=f"{d} hidden layers")
    plt.xlabel("Epoch"); plt.ylabel("Validation accuracy")
    plt.title("2.1 Validation accuracy over epochs by depth")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_1_val_acc_curves_by_depth.png"), dpi=150)
    plt.close()

    # --- Extra: weight histograms per depth ---
    for d in depths:
        plot_weight_histograms(models_depth[d], f"Weights — ReLU depth {d}",
                               f"2_1_weight_hist_depth{d}.png")

    best_depth = depths[int(np.argmax(depth_results["val_acc"]))]
    print(f"\n--- Best depth by validation accuracy: {best_depth} ---")

    print("=== Test set accuracy ===")
    for act in activations:
        te = models_11[act].evaluate(x_test, y_test, verbose=0)[1]
        print(f"  1.1 {act}: test acc = {te:.4f}")
    for v in variants:
        te = models_12[v].evaluate(x_test, y_test, verbose=0)[1]
        print(f"  1.2 {v}: test acc = {te:.4f}")
    for d in depths:
        te = models_depth[d].evaluate(x_test, y_test, verbose=0)[1]
        print(f"  2.1 depth {d}: test acc = {te:.4f}")

    print(f"\nFigures saved  -> {FIG_DIR}")
    print(f"TensorBoard logs -> {LOG_DIR}")
    print(f"\nLaunch TensorBoard with:")
    print(f"  tensorboard --logdir \"{LOG_DIR}\"")


if __name__ == "__main__":
    main()
