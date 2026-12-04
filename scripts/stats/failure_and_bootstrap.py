#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""**E21 · 失败模式再归因 + 关键结论的配对 bootstrap 95% CI**（纯离线复算）。

数据来源全部是已有的逐回合明细（`export/eval_detail/*.json` 与
`export/*_eval.json` 里的 `detail`），**不重新推理、不重训**，
因此本脚本的产物属于「复算」而不是「新增实验」。

明细行口径（`smolvla_finetune_sim.py` 第 421 行注释）：
    [seed, SR, level, ever_found, min_dsurf, timeout, n_collide]

两个产出：
    ① 失败模式分层表：把每个模型的失败回合按
       「从未检出 / 检出但最近距离 >1.5 m / 1.0–1.5 / 0.5–1.0 / <0.5 m」
       分桶，并给出超时占比 —— 回答「剩余差距卡在哪一段」；
    ② 关键两两比较的 **配对 bootstrap** 95% CI（10 000 次重采样，
       与精确 McNemar 互为补充：后者给 p，前者给效应量区间）。

用法：
    python scripts/stats/failure_and_bootstrap.py \
        --out export/e21_failure_bootstrap.json --md export/e21_failure_bootstrap.md
"""
from __future__ import annotations

import argparse
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DET = os.path.join(ROOT, "export", "eval_detail")

# (显示名, 主文件, 追加批次文件或 None, 出处)
MODELS = [
    ("ft_detf（可部署锚点）", "ft_detf_std.json", "ft_detf_std_s16400.json", "表 1"),
    ("ft_gcond（gt 特权上界）", "seed42_ft_gcond_std.json", None, "E13 单种子"),
    ("ft_homoSW（同通道 20 维）", "../ft_homoSW10k_eval.json", None, "E19"),
    ("sweep_det（示范策略）", "demo_sweep_det_std.json", "demo_sweep_det_std_s16400.json", "表 1"),
    ("sweep（特权示范）", "demo_sweep_std.json", "demo_sweep_std_s16400.json", "表 1"),
    ("oracle（特权规划器）", "demo_oracle_std.json", "demo_oracle_std_s16400.json", "表 1"),
    ("random（随机下界）", "demo_random_std.json", "demo_random_std_s16400.json", "表 1"),
]

PAIRS = [
    ("ft_detf（可部署锚点）", "sweep_det（示范策略）"),
    ("ft_detf（可部署锚点）", "oracle（特权规划器）"),
    ("ft_detf（可部署锚点）", "random（随机下界）"),
    ("ft_gcond（gt 特权上界）", "ft_detf（可部署锚点）"),
    ("ft_homoSW（同通道 20 维）", "ft_detf（可部署锚点）"),
]


def load_detail(path, extra=None):
    """读取明细，返回 {seed: (SR, ever_found, min_dsurf, timeout, n_collide)}。

    注意明细有两种宽度：策略回放（`demo_*`）只有 `[seed, SR, level]` 三列，
    模型闭环（`ft_*`）是七列。缺列时用中性值补齐（失败分层只对有七列的模型有意义）。
    """
    out = {}
    for p in [path] + ([extra] if extra else []):
        full = os.path.join(DET, p)
        if not os.path.exists(full):
            continue
        d = json.load(open(full, encoding="utf-8"))
        rows = d["detail"] if "detail" in d else next(iter(d.values()))["detail"]
        for r in rows:
            ever = bool(r[3]) if len(r) > 3 else None
            md = float(r[4]) if len(r) > 4 else float("nan")
            to = bool(r[5]) if len(r) > 5 else None
            nc = int(r[6]) if len(r) > 6 else 0
            out[int(r[0])] = (float(r[1]), ever, md, to, nc)
    return out


def buckets(det):
    """把失败回合分桶。成功回合不参与分层；只有三列的明细（策略回放）跳过。"""
    usable = {k: v for k, v in det.items()
              if v[1] is not None and v[2] == v[2]}
    fails = [v for v in usable.values() if v[0] < 0.5]
    n = len(fails)
    if n == 0:
        return {"n_fail": 0, "n_scored": len(usable), "no_buckets": True}
    never = sum(1 for v in fails if not v[1])
    seen = [v for v in fails if v[1]]
    b = {"n_fail": n, "n_scored": len(usable), "never_found": never,
         "never_found_pct": round(100 * never / n, 1)}
    for lo, hi, key in ((1.5, 1e9, ">1.5 m"), (1.0, 1.5, "1.0–1.5 m"),
                        (0.5, 1.0, "0.5–1.0 m"), (-1, 0.5, "<0.5 m")):
        k = sum(1 for v in seen if lo <= v[2] < hi)
        b[key] = k
        b[key + " %"] = round(100 * k / n, 1)
    b["timeout"] = sum(1 for v in fails if v[3])
    b["timeout %"] = round(100 * b["timeout"] / n, 1)
    b["mean_min_dsurf"] = round(sum(v[2] for v in fails) / n, 2)
    return b


def paired_bootstrap(a, b, n_boot=10000, seed=2026):
    """配对 bootstrap：返回 ΔSR 的 95% CI（百分点）与只用 A 成 / 只用 B 成的计数。"""
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    xa = [1 if a[k][0] > 0.5 else 0 for k in keys]
    xb = [1 if b[k][0] > 0.5 else 0 for k in keys]
    n = len(keys)
    d = sum(xa) / n - sum(xb) / n
    rng = random.Random(seed)
    boot = []
    for _ in range(n_boot):
        s = [rng.randrange(n) for _ in range(n)]
        boot.append(sum(xa[i] for i in s) / n - sum(xb[i] for i in s) / n)
    boot.sort()
    lo = boot[int(0.025 * n_boot)]
    hi = boot[int(0.975 * n_boot) - 1]
    only_a = sum(1 for i in range(n) if xa[i] and not xb[i])
    only_b = sum(1 for i in range(n) if xb[i] and not xa[i])
    return {"n": n, "delta_pp": round(100 * d, 2),
            "ci95_pp": [round(100 * lo, 2), round(100 * hi, 2)],
            "only_a": only_a, "only_b": only_b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="export/e21_failure_bootstrap.json")
    ap.add_argument("--md", default="export/e21_failure_bootstrap.md")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()

    det = {}
    for name, f, extra, src in MODELS:
        det[name] = load_detail(f, extra)
        print(f"{name:26s} n={len(det[name]):4d} SR={100*sum(v[0] for v in det[name].values())/max(len(det[name]),1):5.1f}%")

    fail_tab = {k: buckets(v) for k, v in det.items() if v}
    pairs = {}
    for na, nb in PAIRS:
        r = paired_bootstrap(det[na], det[nb], a.n_boot)
        if r:
            pairs[f"{na} vs {nb}"] = r
            print(f"{na} vs {nb}: Δ {r['delta_pp']:+.2f} pp "
                  f"CI [{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] n={r['n']}")

    json.dump({"note": "离线复算：逐回合明细 → 失败分层 + 配对 bootstrap。不重训不重推理。",
               "n_boot": a.n_boot, "failure": fail_tab, "pairs": pairs},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    L = ["# E21 · 失败模式再归因 + 配对 bootstrap 95% CI（离线复算）", "",
         "> 数据源：`export/eval_detail/*.json` 与 `export/*_eval.json` 的逐回合明细；",
         "> **不重新推理、不重训**，属于对已有结果的复算。", "",
         "## 1 失败模式分层（分母 = 该模型的失败回合数）", "",
         "| 模型 | 回合 n | 可分层 n | 失败 n | 从未检出 | >1.5 m | 1.0–1.5 m | 0.5–1.0 m | <0.5 m | 失败平均最近距离 (m) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, b in fail_tab.items():
        if not b or not b.get("n_fail") or b.get("no_buckets"):
            continue
        L.append(f"| {k} | {len(det[k])} | {b.get('n_scored', 0)} | {b['n_fail']} | "
                 f"{b['never_found']} ({b['never_found_pct']:.1f}%) | "
                 f"{b.get('>1.5 m', 0)} ({b.get('>1.5 m %', 0):.1f}%) | "
                 f"{b.get('1.0–1.5 m', 0)} ({b.get('1.0–1.5 m %', 0):.1f}%) | "
                 f"{b.get('0.5–1.0 m', 0)} ({b.get('0.5–1.0 m %', 0):.1f}%) | "
                 f"{b.get('<0.5 m', 0)} ({b.get('<0.5 m %', 0):.1f}%) | "
                 f"{b['mean_min_dsurf']:.2f} |")
    L += ["", "## 2 关键两两比较的配对 bootstrap 95% CI（ΔSR，百分点）", "",
          "| 对比 | n | ΔSR (pp) | 95% CI | 只 A 成功 | 只 B 成功 |", "|---|---|---|---|---|---|"]
    for k, r in pairs.items():
        L.append(f"| {k} | {r['n']} | **{r['delta_pp']:+.2f}** | "
                 f"[{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] | {r['only_a']} | {r['only_b']} |")
    L += ["", "> CI 不含 0 与精确 McNemar 的显著判定方向一致；两者不矛盾时结论更稳。"]
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"\n已写出 {a.out} 与 {a.md}")


if __name__ == "__main__":
    main()
