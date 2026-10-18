"""
Did the dormancy fix cost safety? hrobust vs a kappa_theta sweep, 8 seeds.

Upload these six files to Colab, then run:

    !python kappa_hrobust_colab.py

Two questions, one sweep.

First: hrobust was never measured at 8 seeds. On 3 seeds it survived lr 0.5
with loss 0.2161 using always-on control, while hadaptive at 8 seeds manages
only 6/8 there. If hrobust is 8/8, the dormancy fix bought low-lr quality by
giving back high-lr safety, and the trade needs rebalancing rather than
tightening.

Second: at lr 0.5 hadaptive shows median u of 0.000 and active blocks of 0.462
while a quarter of seeds explode. The controller is asleep on the typical step
in a regime that kills runs. kappa_theta sets how far a block may travel before
control engages, so lowering it should engage earlier:

    theta_run_b = kappa_theta * scale_b,   dormant while q_b <= theta_run_b

In steady state scale_b tracks q_b, so the steady-state ratio is 1/kappa_theta.
Values below 1.0 are excluded on purpose: the block would never be dormant, the
anti-windup rule would freeze scale_b permanently, and the controller would
silently collapse back into a frozen threshold. kappa_theta = 1.0 sits exactly
on the dormancy edge and is the most aggressive self-consistent setting.

The gain dial is held at alpha = 1.0 throughout, since the 8-seed frontier
showed it cannot be opened at lr 0.2 or above.
"""
from __future__ import annotations

import torch

from run_ystar_family_colab import DEVICE, EPOCHS, LRS
from probe_effectiveness_colab import ProbeOptimiser
from frontier_seeds_colab import (
    KIND,
    SEEDS8,
    _train,
    print_row,
    summarise,
)


KAPPAS = (3.00, 2.00, 1.50, 1.25, 1.00)
BASELINES = ("Adam", "AdamW")


def run_baseline(name, lr, seed):
    def make_opt(model, lr_value):
        params = list(model.parameters())
        if name == "Adam":
            return torch.optim.Adam(params, lr=lr_value)
        return torch.optim.AdamW(params, lr=lr_value)

    return _train(make_opt, lr, seed)


def run_hrobust(lr, seed):
    def make_opt(model, lr_value):
        return ProbeOptimiser(
            model.parameters(),
            lr=lr_value,
            mode="hrobust",
            gain_exp=1.0,
            control=True,
            cstar=True,
        )

    return _train(make_opt, lr, seed)


def run_kappa(kappa, lr, seed):
    def make_opt(model, lr_value):
        return ProbeOptimiser(
            model.parameters(),
            lr=lr_value,
            mode="hadaptive",
            gain_exp=1.0,
            control=True,
            cstar=True,
            kappa_theta=kappa,
        )

    return _train(make_opt, lr, seed)


def labels():
    return list(BASELINES) + ["hrobust"] + [f"k={k:.2f}" for k in KAPPAS]


def sweep():
    table = {}
    for lr in LRS:
        print(f"\n{'=' * 112}")
        print(f"{KIND} | lr={lr} | seeds={SEEDS8} | epochs={EPOCHS}")
        print(f"{'=' * 112}")
        print(
            f"{'method':<14}{'survive':>9}{'90% CI':>14}"
            f"{'median':>11}{'IQR':>18}{'relstep':>12}"
            f"{'actblk':>9}{'u50':>8}"
        )
        for name in BASELINES:
            row = summarise(
                name, [run_baseline(name, lr, s) for s in SEEDS8]
            )
            table[(lr, name)] = row
            print_row(row)

        row = summarise("hrobust", [run_hrobust(lr, s) for s in SEEDS8])
        table[(lr, "hrobust")] = row
        print_row(row)

        for kappa in KAPPAS:
            label = f"k={kappa:.2f}"
            row = summarise(
                label, [run_kappa(kappa, lr, s) for s in SEEDS8]
            )
            table[(lr, label)] = row
            print_row(row)
    return table


def survival_matrix(table):
    print(f"\n{'=' * 112}")
    print("survival matrix (survivors out of 8)")
    print(f"{'=' * 112}")
    header = f"{'method':<14}"
    for lr in LRS:
        header += f"{'lr ' + format(lr, 'g'):>12}"
    print(header)
    for label in labels():
        line = f"{label:<14}"
        for lr in LRS:
            row = table.get((lr, label))
            line += f"{(str(row['survived']) + '/8') if row else 'n/a':>12}"
        print(line)


def engagement(table):
    print(f"\n{'=' * 112}")
    print("control engagement: does lowering kappa actually wake the controller?")
    print(f"{'=' * 112}")
    header = f"{'method':<14}"
    for lr in LRS:
        header += f"{'actblk ' + format(lr, 'g'):>14}{'u50':>8}"
    print(header)
    for label in ["hrobust"] + [f"k={k:.2f}" for k in KAPPAS]:
        line = f"{label:<14}"
        for lr in LRS:
            row = table.get((lr, label))
            if row is None or row["actblk"] is None:
                line += f"{'n/a':>14}{'n/a':>8}"
                continue
            line += f"{row['actblk']:>14.3f}{row['u50']:>8.3f}"
        print(line)


def head_to_head(table):
    print(f"\n{'=' * 112}")
    print("high-lr head to head: always-on control vs dormancy")
    print(f"{'=' * 112}")
    print(
        f"{'lr':>7}{'method':<14}{'survive':>9}{'90% CI':>14}"
        f"{'median':>11}{'IQR':>18}"
    )
    for lr in (0.2, 0.5):
        if lr not in LRS:
            continue
        for label in ["hrobust"] + [f"k={k:.2f}" for k in KAPPAS]:
            row = table.get((lr, label))
            if row is None:
                continue
            band = f"[{row['lo']:.2f},{row['hi']:.2f}]"
            survival = f"{row['survived']}/{row['total']}"
            if row["loss"] is None:
                print(
                    f"{lr:>7g}{label:<14}{survival:>9}{band:>14}"
                    f"{'fail':>11}{'n/a':>18}"
                )
                continue
            iqr = f"{row['q1']:.4f}-{row['q3']:.4f}"
            print(
                f"{lr:>7g}{label:<14}{survival:>9}{band:>14}"
                f"{row['loss']:>11.4f}{iqr:>18}"
            )

    print(f"\n{'=' * 112}")
    print("best setting with no observed failure, per method")
    print(f"{'=' * 112}")
    print(f"{'method':<14}{'best lr':>9}{'best loss':>12}{'clean lrs':>12}")
    for label in labels():
        clean = [
            (lr, table[(lr, label)]["loss"])
            for lr in LRS
            if table.get((lr, label))
            and table[(lr, label)]["loss"] is not None
            and table[(lr, label)]["survived"] == table[(lr, label)]["total"]
        ]
        if not clean:
            print(f"{label:<14}{'n/a':>9}{'none 8/8':>12}{'0':>12}")
            continue
        lr, loss = min(clean, key=lambda item: item[1])
        print(f"{label:<14}{lr:>9g}{loss:>12.4f}{len(clean):>12}")


if __name__ == "__main__":
    print("hrobust vs kappa_theta sweep, 8 seeds, alpha fixed at 1.0")
    print(f"device: {DEVICE}")
    table = sweep()
    survival_matrix(table)
    engagement(table)
    head_to_head(table)
    print(
        "\nReading the result:"
        "\n  hrobust 8/8 at lr 0.5 while k=2.00 is 6/8 -> dormancy cost safety"
        "\n  survival rising as kappa falls           -> tightening buys it back"
        "\n  survival flat as kappa falls             -> the threshold is not"
        "\n    the limiting factor, and u <= 1 saturation is the real ceiling"
        "\n  check actblk and u50 first: if they do not move with kappa, the"
        "\n    controller never engaged and the loss numbers mean nothing"
    )
