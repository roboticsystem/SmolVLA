#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并按布局分片跑的 E1b 定位噪声敏感度结果，并给出 Wilson 95% CI。

为什么需要：`scripts/eval_pose_sensitivity.py` 只写单次运行的表；把 5 个布局
分片并行跑（每片 40 回合/格）能把每格样本量从 10 提到 40，但需要一个合并器。
CI 用 Wilson 区间（二项比例，n=40 时比正态近似可靠）。

用法：
    python scripts/merge_pose_sensitivity.py --dir export/_ps2 \
        --out export/pose_sensitivity_n40.json --md export/pose_sensitivity_n40.md
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="export/_ps2")
    ap.add_argument("--out", default="export/pose_sensitivity_n40.json")
    ap.add_argument("--md", default="export/pose_sensitivity_n40.md")
    a = ap.parse_args()

    rows = []
    for p in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        rows += d["results"]
    if not rows:
        raise SystemExit(f"{a.dir} 下没有分片结果")
    rows.sort(key=lambda r: (r["layout"], r["policy"], r["level_value"]))

    for r in rows:
        n = int(r["n"])
        k = int(round(r["SR"] * n))
        lo, hi = wilson(k, n)
        r["k_success"] = k
        r["SR_ci95"] = [round(100 * lo, 1), round(100 * hi, 1)]

    base = {(r["layout"], r["policy"]): r["SR"] for r in rows if r["level_value"] == 0.0}
    for r in rows:
        b = base.get((r["layout"], r["policy"]), float("nan"))
        r["dSR_pp"] = round(100 * (r["SR"] - b), 1) if b == b else None

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"episodes_per_cell": int(rows[0]["n"]),
               "note": "gauss 位姿噪声；geodesic 策略；40 回合/格；Wilson 95% CI",
               "results": rows}, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    lines = ["# E1b 定位噪声敏感度（n=40/格，geodesic，Wilson 95% CI）", "",
             "| 布局 | σ (m) | SR % [95% CI] | ΔSR vs σ=0 | SPL | NE (m) | 步数 | 碰撞 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['layout']} | {r['level_value']:g} | "
            f"{100*r['SR']:.1f} [{r['SR_ci95'][0]:.1f}, {r['SR_ci95'][1]:.1f}] | "
            f"{r['dSR_pp']:+.1f} pp | {r['SPL']:.3f} | {r['NE']:.2f} | "
            f"{r['steps']:.1f} | {r['n_collide']:.1f} |")
    open(a.md, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"已写出 {a.out} 与 {a.md}（{len(rows)} 行）")


if __name__ == "__main__":
    main()
