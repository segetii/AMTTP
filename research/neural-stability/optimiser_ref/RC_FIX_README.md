# Predictive friction, not clipping

The method is the same object as BSDT / Y* / CanFull: **detect geometric
inconsistency ahead of blow-up, then apply friction γ to the force.**

It is not `clip(‖g‖, τ)`.  Clipping waits for a large gradient and rescales
it.  Here γ is computed from a lagged reference *before* the parameter
update, and can rise while ‖∇L‖ is still moderate.

| File | What |
|------|------|
| `geo_controller.py` | Detect `D` from lagged θ̂, apply `F* = (1−γ)F`, then Adam/SGD steps |
| `ystar_rcfix.py` | Y* with the same `(1−γ)` gate plus RC1–RC3 |
| `bench_geo_colab.py` | Sweep vs SGD / Adam / RMSProp. Clip rows are a *control* only |

## Control law

```
predict θ̂ from F_{t−1}
observe (X, F)
D, E  ←  lagged geometry          # detection, ahead of the update
γ     ←  φ(D, E, N_eff)            # friction; 0 = idle
F*    ←  (1 − γ) F                 # apply friction to the force
base.step() on F*
update reference                   # AFTER the decision
```

γ is independent of raw ‖g‖.  Low `N_eff` ⇒ high uncertainty ⇒ γ → 0
(do nothing until the estimate is trustworthy).  On a convex LinearModel
the geometry is consistent, so γ stays ≈ 0 and the plant is left alone.

## What to read off the bench

Not peak R².  The claim is:

- Linear: `γ_mean ≈ 0` (idle when stable)
- DeepMLP high lr: `γ_max > 0` **and** fewer failures than unwrapped Adam/SGD/RMSProp
- `lead > 0`: γ crossed 0.05 *before* ‖g‖ jumped 10× its median

Clip rows exist only to show the mechanism is different.  If clip survives
and Geo* dies (or the reverse), they are not the same method.

## Colab

Upload the three `.py` files (and `ystar.py` if you want the original in the table):

```python
!python bench_geo_colab.py
```
