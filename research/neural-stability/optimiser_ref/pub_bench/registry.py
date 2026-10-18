"""Frozen method registry for the Y* publication optimiser benchmark."""
from __future__ import annotations

# Protocol (fixed — do not tweak mid-paper)
SEEDS8 = tuple(range(8))
LRS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
Z90 = 1.645

# Core baselines always in the main neural table
CORE_BASELINES = (
    "Adam",
    "AdamW",
    "SGD",
)

# Peer first-order family (algorithm-class coverage for neural optimisers)
PEER_METHODS = (
    "Lion",
    "AdaBelief",
    "RAdam",
    "NAdam",
    "RMSProp",
    "SGD_Nesterov",
)

# Top 7 Y* methods from the optimiser-ref benches
YSTAR_PRODUCTS = (
    "implicit",
    "hadaptive",
    "geo_base",
    "friction",
    "hrobust",
    "ext7",
    "production",
)

# Main neural table = core + peers + products
MAIN_METHODS = CORE_BASELINES + PEER_METHODS + YSTAR_PRODUCTS

# Appendix ablations (T1 Fashion only by default)
ABLATION_METHODS = (
    "geo_snap",
    "geo_hyst",
    "geo_guard",
    "geo_cdct",
    "secant_production",
    "implicit_euler",
    "E",
    "unified",
    "robust",
    "adversarial",
)

# Separate claim: tree / classical vs NN on flat features
TABULAR_METHODS = (
    "lightgbm",
    "xgboost",
    "random_forest",
    "Adam",
    "hadaptive",
    "geo_base",
)
TABULAR_TASKS = (
    "tabular_synthetic",
    "tabular_fashion",
)

# Per-tier fixed budgets (Colab / single-GPU) — larger batches when CUDA available
TIER_BUDGET = {
    "synthetic_linear": {"epochs": 14, "batch_size": 256},
    "synthetic_mlp": {"epochs": 14, "batch_size": 256},
    "fashion_cnn": {"epochs": 8, "batch_size": 256},
    "cifar_resnet18": {"epochs": 20, "batch_size": 256},
    "agnews_transformer": {"epochs": 5, "batch_size": 128},
}

# Quick mode shortens epochs and subsets for smoke tests
TIER_BUDGET_QUICK = {
    "synthetic_linear": {"epochs": 2, "batch_size": 256},
    "synthetic_mlp": {"epochs": 2, "batch_size": 256},
    "fashion_cnn": {
        "epochs": 1,
        "batch_size": 256,
        "max_train_samples": 2048,
        "max_test_samples": 512,
    },
    "cifar_resnet18": {
        "epochs": 1,
        "batch_size": 128,
        "max_train_samples": 2048,
        "max_test_samples": 512,
    },
    "agnews_transformer": {
        "epochs": 1,
        "batch_size": 128,
        "train_subset": 2000,
        "test_subset": 500,
    },
}

MAIN_TASKS = (
    "synthetic_linear",
    "synthetic_mlp",
    "fashion_cnn",
    "cifar_resnet18",
    "agnews_transformer",
)

# Cheaper peer-comparison default (skip CIFAR full grid if desired)
PEER_TASKS = (
    "synthetic_mlp",
    "fashion_cnn",
)

ABLATION_TASKS = ("fashion_cnn",)

LR_BANDS = {
    "safe": (1e-3, 3e-3),
    "mid": (1e-2, 3e-2),
    "aggressive": (1e-1, 3e-1),
}

# Algorithm-class map for paper writing / summary tags
ALGORITHM_CLASS = {
    "Adam": "adaptive_moment",
    "AdamW": "adaptive_moment",
    "RAdam": "adaptive_moment",
    "NAdam": "adaptive_moment",
    "AdaBelief": "adaptive_moment",
    "RMSProp": "adaptive_rms",
    "SGD": "momentum",
    "SGD_Nesterov": "momentum",
    "Lion": "sign_momentum",
    "hadaptive": "ystar_ext7",
    "hrobust": "ystar_ext7",
    "geo_base": "ystar_ext7",
    "implicit": "ystar_curvature",
    "friction": "ystar_scalar",
    "ext7": "ystar_ext7",
    "production": "ystar_cstar",
    "lightgbm": "tree_boosting",
    "xgboost": "tree_boosting",
    "random_forest": "tree_bagging",
}
