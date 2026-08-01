"""
roc_analysis.py
-----------------
Assignment 5, Parts C & D: reads scores.json (from collect_scores.py),
plots the score-distribution histogram + ROC curve, prints the terminal
report, and prints the threshold-sensitivity table.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from roc_utils import roc_curve, equal_error_rate, tar_at_far, tar_far_at_threshold


def main(scores_path="scores.json"):
    with open(scores_path) as f:
        data = json.load(f)

    genuine = np.array(data["genuine"])
    impostor = np.array(data["impostor"])
    meta = data["metadata"]

    thresholds, tars, fars = roc_curve(genuine, impostor)
    eer, eer_threshold = equal_error_rate(thresholds, tars, fars)
    tar_far1, _ = tar_at_far(thresholds, tars, fars, 0.01)
    tar_far01, _ = tar_at_far(thresholds, tars, fars, 0.001)

    print("=== ROC Analysis Results ===")
    print(f"Genuine pairs:        {meta['n_genuine_pairs']}")
    print(f"Impostor pairs:       {meta['n_impostor_pairs']}")
    print(f"EER:                  {eer:.1%}   (threshold = {eer_threshold:.3f})")
    print(f"TAR @ FAR = 1%:       {tar_far1:.1%}")
    print(f"TAR @ FAR = 0.1%:     {tar_far01:.1%}")
    print(f"Recommended threshold: {eer_threshold:.3f}  (at EER)")

    # --- Part D: threshold sensitivity table --------------------------
    check_thresholds = sorted(set(
        list(np.round(np.linspace(genuine.min(), genuine.max(), 6), 2)) + [eer_threshold, 0.4]
    ))
    print("\nThreshold | TAR (%) | FAR (%) | FRR (%) | Notes")
    print("-" * 60)
    for th in check_thresholds:
        tar, far, frr = tar_far_at_threshold(genuine, impostor, th)
        note = ""
        if abs(th - eer_threshold) < 1e-6:
            note = "<- EER point"
        elif abs(th - 0.4) < 1e-6:
            note = "(current project threshold)"
        elif far > 0.4:
            note = "Too permissive"
        elif far < 0.02:
            note = "Too restrictive"
        print(f"  {th:.2f}    | {tar*100:6.1f}  | {far*100:6.1f}  | {frr*100:6.1f}  | {note}")

    # --- Plots ----------------------------------------------------------
    plt.figure(figsize=(7, 4.5))
    plt.hist(genuine, bins=15, alpha=0.6, color="green", label="Genuine")
    plt.hist(impostor, bins=15, alpha=0.6, color="red", label="Impostor")
    plt.axvline(eer_threshold, color="black", linestyle="--", label=f"EER threshold ({eer_threshold:.2f})")
    plt.xlabel("Match score")
    plt.ylabel("Count")
    plt.title("Genuine vs Impostor Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig("score_distribution_matching.png", dpi=130)
    plt.close()

    far_idx_1 = int(np.argmin(np.abs(fars - 0.01)))
    far_idx_01 = int(np.argmin(np.abs(fars - 0.001)))
    eer_idx = int(np.argmin(np.abs(fars - (1 - tars))))

    plt.figure(figsize=(6, 6))
    plt.plot(fars * 100, tars * 100, color="steelblue", label="ROC")
    plt.scatter([fars[eer_idx] * 100], [tars[eer_idx] * 100], color="black", zorder=5, label=f"EER ({eer:.1%})")
    plt.axhline(tars[far_idx_1] * 100, color="orange", linestyle=":", label=f"TAR@FAR=1% ({tars[far_idx_1]:.1%})")
    plt.axhline(tars[far_idx_01] * 100, color="purple", linestyle=":", label=f"TAR@FAR=0.1% ({tars[far_idx_01]:.1%})")
    plt.xlabel("FAR (%)")
    plt.ylabel("TAR (%)")
    plt.title("ROC Curve - Fingerprint Matching")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=130)
    plt.close()

    print("\nSaved score_distribution_matching.png and roc_curve.png")


if __name__ == "__main__":
    main()
