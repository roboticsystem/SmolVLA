#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""**「找对 / 走错」分解**（纯离线复算，不重新推理、不重训）。

## 为什么需要这个脚本

评审意见：「为什么能解释『走错／找对』」。
现有的表只分别报 `FrontTCR` 与 `wrong_sel_rate` 两个数，**没有把终点指标
拆成两个可解释因子**，因此讲不出因果链。本脚本把每个回合标成
「找对 / 找错」与「走对 / 走错」两类，输出四象限计数与**全概率分解**：

    E[FrontTCR] = P(找对)·E[FrontTCR | 找对] + P(找错)·E[FrontTCR | 找错]

右端两项可直接读出两个机制各自贡献了多少：
- 第一项低 → 失败卡在「走错」（选对了人但机位/距离/朝向没跟上）；
- 第二项低且 P(找错) 高 → 失败卡在「找错」（选错目标，走对也没用）。

导航侧同理，用已有失败分桶回答「没找对」与「找对但走不到」各占多少：
失败回合里 `never_found` 是「没找对」，`min_dsurf > 1.5 m` 是「找对但走不到」。

## 判定口径（阈值可用命令行改，正文用主档）

- **找对（回合级）**：`init_sel_correct == 1` 且 `wrong_sel_rate <= --wrong-thresh`
  （默认 0.10，即全程误锁步数不超过 10%）
- **走对（回合级）**：`FrontTCR >= --tcr-thresh`（默认 0.5，与 `vlog_pairs.py` 一致）

阈值敏感性：`--sensitivity 0.05,0.10,0.20` 各出一版「找对率」，
`FrontTCR` 均值本身与阈值无关。

## 用法

    python scripts/stats/walk_find_decomp.py \
        --out export/walk_find_decomp.json --md export/walk_find_decomp.md
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_JSONS = [
    "export/vlog_front.json",
    "export/vlog_view.json",
    "export/vlog_reid.json",
]
NAV_JSON = "export/e21_failure_bootstrap.json"


# ------------------------------------------------------------------ 读入
def load_vlog(paths):
    """→ {「策略|场景」: [逐回合 dict, ...]}（三个文件合并，同键以先出现者为准）。"""
    out = {}
    for rel in paths:
        full = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if not os.path.exists(full):
            print(f"[skip] 缺文件 {rel}")
            continue
        data = json.load(open(full, encoding="utf-8"))
        for key, val in data.items():
            rows = val.get("rows") or []
            rows = [r for r in rows
                    if "FrontTCR" in r and "wrong_sel_rate" in r
                    and "init_sel_correct" in r]
            if rows and key not in out:
                out[key] = rows
    return out


def is_found(r, wrong_thresh):
    try:
        init = float(r.get("init_sel_correct", 0.0) or 0.0)
        wrong = float(r.get("wrong_sel_rate", 1.0))
    except (TypeError, ValueError):
        return False
    return init >= 0.5 and wrong <= wrong_thresh


def is_walked(r, tcr_thresh):
    try:
        return float(r.get("FrontTCR", 0.0)) >= tcr_thresh
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------ 统计
def decompose(rows, wrong_thresh, tcr_thresh):
    """单格（一个策略×一个场景）的四象限 + 全概率分解。"""
    n = len(rows)
    tcr = np.array([float(r.get("FrontTCR", 0.0)) for r in rows], float)
    found = np.array([is_found(r, wrong_thresh) for r in rows], bool)
    walked = np.array([is_walked(r, tcr_thresh) for r in rows], bool)

    n_found = int(found.sum())
    n_walked = int(walked.sum())
    quad = {
        "找对且走对": int((found & walked).sum()),
        "找对但走错": int((found & ~walked).sum()),
        "找错但走对": int((~found & walked).sum()),
        "找错又走错": int((~found & ~walked).sum()),
    }
    p_found = n_found / n if n else float("nan")
    tcr_found = float(tcr[found].mean()) if n_found else float("nan")
    tcr_wrong = float(tcr[~found].mean()) if (n - n_found) else float("nan")
    term_found = p_found * (0.0 if not n_found else tcr_found)
    term_wrong = (1.0 - p_found) * (0.0 if n_found == n else tcr_wrong)
    return {
        "n": n,
        "mean_FrontTCR": float(tcr.mean()) if n else float("nan"),
        "p_found": p_found,
        "p_walked": n_walked / n if n else float("nan"),
        "p_found_and_walked": (n and quad["找对且走对"] / n) or float("nan"),
        "FrontTCR_given_found": tcr_found,
        "FrontTCR_given_wrong": tcr_wrong,
        "term_found": term_found,
        "term_wrong": term_wrong,
        "identity_gap": abs(term_found + term_wrong - (float(tcr.mean()) if n else 0.0)),
        "quadrants": quad,
        "wrong_sel_mean": float(np.mean([float(r.get("wrong_sel_rate", 0.0))
                                         for r in rows])) if n else float("nan"),
        "switches_mean": float(np.mean([float(r.get("switches", 0.0))
                                        for r in rows])) if n else float("nan"),
        "collide_mean": float(np.mean([float(r.get("n_collide", 0.0))
                                       for r in rows])) if n else float("nan"),
    }


def boot_ci(rows, wrong_thresh, tcr_thresh, n_boot=4000, seed=0):
    """对 p_found / FrontTCR|找对 / 四象限占比做配对 bootstrap 95% CI。"""
    n = len(rows)
    if n == 0:
        return {}
    tcr = np.array([float(r.get("FrontTCR", 0.0)) for r in rows], float)
    found = np.array([is_found(r, wrong_thresh) for r in rows], bool)
    rng = np.random.default_rng(seed)
    rec = {"p_found": [], "p_found_and_walked": [], "tcr_given_found": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        f = found[idx]
        t = tcr[idx]
        rec["p_found"].append(float(f.mean()))
        walked = t >= tcr_thresh
        rec["p_found_and_walked"].append(float((f & walked).mean()))
        rec["tcr_given_found"].append(float(t[f].mean()) if f.any() else float("nan"))
    out = {}
    for k, vals in rec.items():
        arr = np.array(vals, float)
        arr = arr[~np.isnan(arr)]
        if len(arr):
            out[k] = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
    return out


def nav_split(path):
    """导航侧：失败回合里「没找对」与「找对但走不到」各占多少。"""
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if not os.path.exists(full):
        return {}
    data = json.load(open(full, encoding="utf-8"))
    out = {}
    for name, f in (data.get("failure") or {}).items():
        if f.get("n_fail", 0) <= 0:
            continue
        n_fail = int(f["n_fail"])
        never = int(f.get("never_found", 0))
        far = int(f.get(">1.5 m", 0))
        mid = int(f.get("1.0–1.5 m", 0)) + int(f.get("0.5–1.0 m", 0)) \
            + int(f.get("<0.5 m", 0))
        out[name] = {
            "n_scored": int(f.get("n_scored", 0)),
            "n_fail": n_fail,
            "never_found": never,
            "never_found_pct_of_fail": 100.0 * never / n_fail,
            "far_gt1.5m": far,
            "far_gt1.5m_pct_of_fail": 100.0 * far / n_fail,
            "near_le1.5m": mid,
            "near_le1.5m_pct_of_fail": 100.0 * mid / n_fail,
            "mean_min_dsurf": f.get("mean_min_dsurf"),
        }
    return out


# ------------------------------------------------------------------ 输出
def fmt(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if v != v else f"{v:.{nd}f}"


def write_md(res, sens, sens_list, nav, path, wrong_thresh, tcr_thresh):
    L = ["# 「找对 / 走错」分解（离线复算）", "",
         f"> 口径：找对 = `init_sel_correct==1` 且 `wrong_sel_rate ≤ {wrong_thresh}`；"
         f"走对 = `FrontTCR ≥ {tcr_thresh}`。",
         "> 恒等式：`E[FrontTCR] = P(找对)·E[FrontTCR|找对] + P(找错)·E[FrontTCR|找错]`。",
         "> 数据来自 `export/vlog_{front,view,reid}.json` 的逐回合 rows，不重跑仿真。", ""]

    for fname, cells in res.items():
        L += [f"## {fname}", "",
              "| 场景 | 策略 | n | P(找对) | E[FrontTCR\\|找对] | 贡献项① | P(找错) | "
              "E[FrontTCR\\|找错] | 贡献项② | 实测 E[FrontTCR] | 找对且走对 | 找对但走错 | 找错但走对 | 找错又走错 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for (scen, pol), d in sorted(cells.items()):
            q = d["quadrants"]
            L.append(
                f"| {scen} | {pol} | {d['n']} | {fmt(d['p_found'])} | "
                f"{fmt(d['FrontTCR_given_found'])} | {fmt(d['term_found'])} | "
                f"{fmt(1-d['p_found'])} | {fmt(d['FrontTCR_given_wrong'])} | "
                f"{fmt(d['term_wrong'])} | {fmt(d['mean_FrontTCR'])} | "
                f"{q['找对且走对']} | {q['找对但走错']} | {q['找错但走对']} | {q['找错又走错']} |")
        L.append("")

    if sens:
        L += ["## 阈值敏感性（找对率随 wrong_sel 阈值变化）", "",
              "| 场景 | 策略 | " + " | ".join(f"P(找对)@{w}" for w in sens_list) + " |",
              "|---|---|" + "---:|" * len(sens_list)]
        for (scen, pol), vals in sorted(sens.items()):
            L.append(f"| {scen} | {pol} | " + " | ".join(fmt(v) for v in vals) + " |")
        L.append("")

    if nav:
        L += ["## 导航基准：失败回合的两个来源", "",
              "| 模型 | 评测回合 | 失败 | 没找对（never_found） | 找对但走不到（>1.5 m） | ≤1.5 m 未达标 | 平均最近表面距 (m) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for name, d in nav.items():
            L.append(f"| {name} | {d['n_scored']} | {d['n_fail']} | "
                     f"{d['never_found']}（{d['never_found_pct_of_fail']:.1f}%） | "
                     f"{d['far_gt1.5m']}（{d['far_gt1.5m_pct_of_fail']:.1f}%） | "
                     f"{d['near_le1.5m']}（{d['near_le1.5m_pct_of_fail']:.1f}%） | "
                     f"{d['mean_min_dsurf']} |")
        L.append("")

    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description="找对/走错 分解（离线复算）")
    ap.add_argument("--jsons", nargs="*", default=DEFAULT_JSONS)
    ap.add_argument("--nav-json", default=NAV_JSON)
    ap.add_argument("--wrong-thresh", type=float, default=0.10)
    ap.add_argument("--tcr-thresh", type=float, default=0.5)
    ap.add_argument("--sensitivity", default="0.05,0.10,0.20")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--out", default="export/walk_find_decomp.json")
    ap.add_argument("--md", default="export/walk_find_decomp.md")
    a = ap.parse_args()

    data = load_vlog(a.jsons)
    if not data:
        raise SystemExit("没有可用的 Vlog 明细，检查 --jsons")

    sens_list = [float(x) for x in a.sensitivity.split(",") if x.strip()]
    res = {"Vlog 全部": {}}
    sens, detail = {}, {}
    for key, rows in data.items():
        pol, scen = key.split("|", 1)
        cells = res["Vlog 全部"]
        cells[(scen, pol)] = decompose(rows, a.wrong_thresh, a.tcr_thresh)
        sens[(scen, pol)] = [sum(is_found(r, w) for r in rows) / len(rows)
                             for w in sens_list]
        detail[key] = {"decomp": cells[(scen, pol)],
                       "boot_ci": boot_ci(rows, a.wrong_thresh, a.tcr_thresh,
                                          n_boot=a.boot)}

    nav = nav_split(a.nav_json)
    out = {
        "config": {"wrong_thresh": a.wrong_thresh, "tcr_thresh": a.tcr_thresh,
                   "sensitivity": sens_list, "n_boot": a.boot,
                   "jsons": a.jsons, "nav_json": a.nav_json},
        "cells": {k: v["decomp"] for k, v in detail.items()},
        "boot_ci": {k: v["boot_ci"] for k, v in detail.items()},
        "threshold_sensitivity": {f"{s}|{p}": v for (s, p), v in sens.items()},
        "nav_failure_split": nav,
    }
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, a.out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    write_md(res, sens, sens_list, nav, os.path.join(ROOT, a.md),
             a.wrong_thresh, a.tcr_thresh)

    gaps = [v["decomp"]["identity_gap"] for v in detail.values()]
    print(f"cells={len(detail)}  恒等式最大偏差={max(gaps):.2e}  → {a.out} / {a.md}")


if __name__ == "__main__":
    main()
