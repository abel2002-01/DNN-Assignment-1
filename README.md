# DNN Assignment 1 — Abel Adissu (GSR/7389/18)

Deep neural networks on **Fashion-MNIST** with Keras 3 (PyTorch backend): activation comparisons (sigmoid / tanh / ReLU), ReLU variants, and depth experiments.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
```

## Run

```powershell
python dnn_assignment.py
```

Quick test (few epochs, smaller figures):

```powershell
python dnn_assignment.py --quick
```

- **Figures** are written to `figures/`
- **TensorBoard** logs: `tb_logs/` — then `tensorboard --logdir tb_logs`

## Repo layout

| Item | Description |
|------|-------------|
| `dnn_assignment.py` | Training, plots, optional TensorBoard |
| `requirements.txt` | Python dependencies |
| `figures/` | Generated PNGs (curves, confusion matrices, etc.) |
| `presentation.tex` / `report.tex` | LaTeX sources |
| `speaker_notes.tex` | Optional speaking script |

## Experiments

1. **1.1** — Sigmoid vs tanh vs ReLU (6×128 MLP) + pre-activation gradient plot  
2. **1.2** — ReLU vs Leaky ReLU vs PReLU  
3. **2.1** — Depth 2 / 4 / 8 (ReLU, width 128)

Seed: **42** for reproducibility.
