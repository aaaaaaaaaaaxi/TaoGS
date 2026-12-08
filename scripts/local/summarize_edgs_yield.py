#!/usr/bin/env python
"""Summarise the per-stage EDGS candidate yield measured by probe_edgs_yield.py."""

import json
import sys

import numpy as np


def load(path):
    j = json.load(open(path))
    recs = j["records"]
    out = {}
    out["dataset"] = j["dataset"]
    out["n_cameras"] = j["n_cameras"]
    out["matches_per_ref"] = j["matches_per_ref"]
    out["tolerance"] = j["proj_err_tolerance"]
    out["n_sources"] = len(recs)
    out["mean_fg_ratio"] = float(np.mean([r["fg_ratio_src"] for r in recs]))
    out["sample_hit_fg_B"] = float(np.mean([r["sample_hit_rate_fg_B"] for r in recs]))
    out["certainty_fg_mass"] = float(np.mean([r["certainty_fg_mass"] for r in recs]))
    out["n_sampled"] = float(np.mean([r["n_sampled"] for r in recs]))
    out["n_mask_pass"] = float(np.mean([r["n_mask_pass"] for r in recs]))
    out["n_proj_ok"] = float(np.mean([r["n_proj_ok"] for r in recs]))
    out["mask_pass_rate"] = out["n_mask_pass"] / max(out["n_sampled"], 1)
    out["proj_pass_rate"] = out["n_proj_ok"] / max(out["n_mask_pass"], 1)
    # The counters above are per-pair averages; the totals are their sums.
    out["total_candidates"] = float(sum(r["n_proj_ok"] for r in recs))
    out["total_mask_pass"] = float(sum(r["n_mask_pass"] for r in recs))
    out["total_sampled"] = float(sum(r["n_sampled"] for r in recs))
    out["mask_pass_rate_total"] = out["total_mask_pass"] / max(out["total_sampled"], 1)
    out["proj_pass_rate_total"] = out["total_candidates"] / max(out["total_mask_pass"], 1)
    out["per_pair_pct"] = out["n_proj_ok"] / max(out["matches_per_ref"], 1)
    out["zero_pairs"] = [r["source"] for r in recs if r["n_proj_ok"] == 0]
    return out, recs


def main():
    paths = sys.argv[1:]
    summaries = []
    for p in paths:
        s, recs = load(p)
        summaries.append((s, recs))

    hdr = ("dataset", "views", "pairs", "fg%", "certFgMass", "sampleHitFgB",
           "maskPass%", "projPass%", "perPair%", "total")
    print("%-10s %6s %6s %7s %10s %11s %10s %9s %9s %9s" % hdr)
    for s, _ in summaries:
        print("%-10s %6d %6d %7.2f %10.4f %11.4f %10.4f %9.4f %9.4f %9.0f" % (
            s["dataset"], s["n_cameras"], s["n_sources"], s["mean_fg_ratio"] * 100,
            s["certainty_fg_mass"], s["sample_hit_fg_B"], s["mask_pass_rate_total"] * 100,
            s["proj_pass_rate_total"] * 100, s["per_pair_pct"] * 100, s["total_candidates"]))
        if s["zero_pairs"]:
            print("           零产出配对 %d/%d: %s" % (
                len(s["zero_pairs"]), s["n_sources"], s["zero_pairs"]))

    if len(summaries) == 2:
        a, b = summaries[0][0], summaries[1][0]
        print()
        print("比值 %s / %s:" % (a["dataset"], b["dataset"]))
        print("  配对数        %8.2f x  (%.0f vs %.0f pairs)" % (
            a["n_sources"] / b["n_sources"], a["n_sources"], b["n_sources"]))
        print("  掩膜通过率    %8.2f x  (%.4f vs %.4f)" % (
            a["mask_pass_rate_total"] / b["mask_pass_rate_total"],
            a["mask_pass_rate_total"], b["mask_pass_rate_total"]))
        print("  投影误差通过率%8.2f x  (%.4f vs %.4f)" % (
            a["proj_pass_rate_total"] / b["proj_pass_rate_total"],
            a["proj_pass_rate_total"], b["proj_pass_rate_total"]))
        print("  每对产出      %8.2f x  (%.1f%% vs %.1f%%)" % (
            a["per_pair_pct"] / b["per_pair_pct"], a["per_pair_pct"] * 100, b["per_pair_pct"] * 100))
        print("  总候选        %8.2f x  (%.0f vs %.0f)" % (
            a["total_candidates"] / b["total_candidates"],
            a["total_candidates"], b["total_candidates"]))
        print("  确定性前景质量%7.2f x  (%.4f vs %.4f)" % (
            a["certainty_fg_mass"] / b["certainty_fg_mass"], a["certainty_fg_mass"], b["certainty_fg_mass"]))
        print()
        print("  分解: 总数比 = 配对数比 x 每对存活率比 = %.2f x %.2f = %.2f" % (
            a["n_sources"] / b["n_sources"],
            (a["total_candidates"] / a["n_sources"]) / (b["total_candidates"] / b["n_sources"]),
            a["total_candidates"] / b["total_candidates"]))

    # 逐源明细
    for s, recs in summaries:
        print("\n--- %s 逐源视图明细 ---" % s["dataset"])
        recs = sorted(recs, key=lambda r: r["n_proj_ok"])
        print("%5s %5s %8s %10s %10s %8s %8s %8s" % (
            "src", "nb", "fg%", "certFgMass", "sampleHit", "maskPass", "projOk", "perPair%"))
        for r in recs:
            per = 100.0 * r["n_proj_ok"] / max(r["n_sampled"], 1)
            print("%5d %5d %8.2f %10.4f %10.4f %8d %8d %8.2f" % (
                r["source"], r["neighbour"], r["fg_ratio_src"] * 100,
                r["certainty_fg_mass"], r["sample_hit_rate_fg_B"],
                r["n_mask_pass"], r["n_proj_ok"], per))


if __name__ == "__main__":
    main()
