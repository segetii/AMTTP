# Canonical ODE on the US-macro state, then score the path

The original pack scored FRED snapshots. That was the wrong object. This
pack integrates the locked ODE and scores **that trajectory**.

## Pipeline

1. Economic transforms, frozen \(G_\star\) on **1993Q1–1997Q2**.
2. \(L_N\) = stabilized VAR(1) generator on fit-calm \(Z\) only.
3. Start from observed \(Z\) at the last fit-calm quarter. No snap-back.
4. Integrate, one observation-unit per quarter,
   \(\dot Z = L_N Z - g_X - \gamma\, a\, g_X\),
   with \(C^\star_t = 2\lambda_{\max}(G_t)-1\) every step.
5. Score the CSV path: \(E\) vs \(C^\star\), peak \(E\), \(\alpha\).

`gate=signed` is the AMOC locked form. `gate=plus` is Version 3 \(\alpha_+\).

## Run

```bash
pip install -r requirements.txt
python run_experiment.py
```

Writes `ode_controlled_*.csv` and `ode_uncontrolled_*.csv`.

## Result of that pipeline

\(L_N\) is **underdetermined** (17 transitions, 5 or 8 dimensions). After the
stability reflection, \(\max\mathrm{Re}\,\sigma(L_N)<0\). The always-on
\(-g_X\) then pulls \(E\) to 0.

Headline (5 channels, signed \(\alpha\)):

- \(C^\star=1.23\) (constant: \(G\) is frozen)
- Peak \(E=3.88\) on the **start** date 1997Q2, then \(E\to 0\)
- Share \(E\ge C^\star\) = **0.9%** (the first quarter only)
- \(\alpha>0\) never. Controlled and uncontrolled paths coincide.
- Version 3 \(\alpha_+\) is the same path. 8 channels: same decay to 0.

This is not a US recession detector. It is a free-run of a stabilized
linear plant from 1997Q2. NBER dates do not apply to that path.
