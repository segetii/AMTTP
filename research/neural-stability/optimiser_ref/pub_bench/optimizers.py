"""Build optimisers for the publication benchmark (reuse existing Y* classes)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_REF = Path(__file__).resolve().parent.parent
if str(_REF) not in sys.path:
    sys.path.insert(0, str(_REF))

from run_ystar_family_colab import YStarFamily  # noqa: E402
from run_ystar_geometry_colab import YStarGeometry  # noqa: E402
from run_ystar_geometry_cdct_colab import YStarGeometryCDCT  # noqa: E402
from run_ystar_implicit_colab import YStarImplicit  # noqa: E402
from run_ystar_production_colab import YStarProduction  # noqa: E402
from run_ystar_secant_production_colab import YStarSecantProduction  # noqa: E402
from run_ystar_vector_handover_colab import YStarVectorHandover  # noqa: E402

from .peer_optimizers import PEER_OPTIMIZER_NAMES, make_peer_optimizer  # noqa: E402

SCALAR_MODES = (
    "E",
    "unified",
    "robust",
    "adversarial",
    "friction",
    "ext7",
)


def make_optimizer(name: str, model, lr: float):
    params = list(model.parameters())
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr)
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name in PEER_OPTIMIZER_NAMES:
        return make_peer_optimizer(name, params, lr)
    if name in ("hadaptive", "hrobust"):
        return YStarVectorHandover(params, lr=lr, mode=name)
    if name == "geo_base":
        return YStarGeometry(params, lr=lr, variant="geo_base")
    if name in ("geo_snap", "geo_hyst", "geo_guard"):
        return YStarGeometry(params, lr=lr, variant=name)
    if name == "geo_cdct":
        return YStarGeometryCDCT(params, lr=lr)
    if name == "implicit":
        return YStarImplicit(params, lr=lr, integrator="phi1")
    if name == "implicit_euler":
        return YStarImplicit(params, lr=lr, integrator="euler")
    if name == "production":
        return YStarProduction(params, lr=lr)
    if name == "secant_production":
        return YStarSecantProduction(params, lr=lr)
    if name in SCALAR_MODES:
        return YStarFamily(params, lr=lr, mode=name)
    raise KeyError(f"unknown method: {name}")


def is_ystar(optimizer) -> bool:
    return isinstance(optimizer, YStarFamily)
