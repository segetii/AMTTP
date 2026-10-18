# Residual Mixture-of-Experts v1

Replaces fixed GMM residual modes with end-to-end CRPS-trained experts gated on Canonical state.

**Verdict vs GMM:** YES

MoE beats GMM residual modes on CRPS in 3/4 cells

Residual behaviours are task-dependent dynamical hypotheses (learned experts), not fixed geometric clusters in residual space
