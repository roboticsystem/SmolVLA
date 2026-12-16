#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vlog 结果配对检验：按 seed 对齐配对（回合级 McNemar 精确检验 + 配对 bootstrap）。

用法：
  python scripts/stats/vlog_pairs.py --json export/vlog_front.json \
      --pairs "vlog_full|vlog_rear,vlog_front_view|vlog_front" \
      --metric FrontTCR --thresh 0.5 --out export/vlog_front_pairs.md
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = running
    return adj.tolist()


def bootstrap_ci(vals, n=4000, alpha=0.05, seed=0):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        idx = rng.integers(0, len(vals), len(vals))
        means.append(float(vals[idx].mean()))
    return float(np.percentile(means, 100 * alpha / 2)), \
        float(np.percentile(means, 100 * (1 - alpha / 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--pairs", required=True,
                    help="逗号分隔的 实验臂|对照臂")
    ap.add_argument("--metric", default="FrontTCR")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    data = json.load(open(a.json))
    pairs = [p.split("|") for p in a.pairs.split(",") if "|" in p]
    scenarios = sorted({k.split("|")[1] for k in data})
    lines = [f"# Vlog 配对检验（{a.metric}, 阈值 {a.thresh}）", "",
             "| 场景 | 比较 | n | Δ均值 | bootstrap 95% CI | McNemar b/c | p | p_holm |",
             "|---|---|---|---|---|---|---|---|"]
    records = []
    for sc in scenarios:
        sc_res = []
        for arm, base in pairs:
            k1, k2 = f"{arm}|{sc}", f"{base}|{sc}"
            if k1 not in data or k2 not in data:
                continue
            r1 = {r["seed"]: r for r in data[k1]["rows"]}
            r2 = {r["seed"]: r for r in data[k2]["rows"]}
            seeds = sorted(set(r1) & set(r2))
            if not seeds:
                continue
            x1 = np.array([r1[s][a.metric] for s in seeds], float)
            x2 = np.array([r2[s][a.metric] for s in seeds], float)
            d = x1 - x2
            dmean = float(d.mean())
            lo, hi = bootstrap_ci(d)
            h1, h2 = x1 >= a.thresh, x2 >= a.thresh
            b = int(np.sum(h1 & ~h2))
            c = int(np.sum(~h1 & h2))
            p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5,
                                                       alternative="two-sided").pvalue)
            sc_res.append({
                "sc": sc, "arm": arm, "base": base, "n": len(seeds),
                "dmean": dmean, "lo": lo, "hi": hi, "b": b, "c": c, "p": p,
                "metric": a.metric,
            })
        if sc_res:
            adj = holm([r["p"] for r in sc_res])
            for r, ph in zip(sc_res, adj):
                r["p_holm"] = ph
                records.append(r)
    for r in records:
        lines.append(
            "| %s | %s vs %s | %d | %+.3f | [%+.3f, %+.3f] | %d/%d | %.4g | %.4g |"
            % (r["sc"], r["arm"], r["base"], r["n"], r["dmean"], r["lo"],
               r["hi"], r["b"], r["c"], r["p"], r["p_holm"]))
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
        print("已写入", a.out)


if __name__ == "__main__":
    main()
