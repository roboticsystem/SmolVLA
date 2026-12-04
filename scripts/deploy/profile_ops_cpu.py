#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""**ARM64 CPU 侧算子级耗时归因**（配合 `bench_cpu_proxy.py` 使用）。

为什么要这一层：只报「端到端 812 ms / 1.23 Hz」无法指导优化——
必须知道时间花在**视觉塔卷积**、**注意力**还是**动作去噪**上，
第 5 章的「裁剪—量化—缓存三级协同」才有落点。

做法：打开 ORT 的 profile，跑 N 次 prefix + N 次 denoise，
按 `op_type` 聚合 `dur`，输出占比。注意 ORT 的 profile 记录是
**异步写入**的，需在 `session.end_profiling()` 之前跑完并显式关闭。

用法：
    python scripts/deploy/profile_ops_cpu.py --dir export/e7_cpu_proxy \
        --runs 5 --threads 4 --out export/e7_cpu_proxy/op_profile.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np


def load_feed(npz):
    """从 bench 目录的 feeds.npz 读取输入（由 bench_cpu_proxy 落盘）。"""
    d = np.load(npz, allow_pickle=True)
    return {k: d[k] for k in d.files if not k.startswith("__")}


def profile_one(path, feed, runs, threads, tag):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_profiling = True
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

    out = {}
    for _ in range(2):
        out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
    for _ in range(max(runs - 2, 1)):
        out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
    prof = sess.end_profiling()

    ev = json.load(open(prof, encoding="utf-8"))
    os.remove(prof)
    agg = collections.defaultdict(lambda: [0.0, 0])
    for e in ev:
        if e.get("cat") != "Node" or "dur" not in e:
            continue
        op = (e.get("args") or {}).get("op_name") or e.get("name", "").rsplit("_", 1)[0]
        agg[op][0] += float(e["dur"])
        agg[op][1] += 1
    total = sum(v[0] for v in agg.values()) or 1.0
    rows = [{"op": k, "ms_per_run": round(v[0] / 1e3 / runs, 2),
             "pct": round(100 * v[0] / total, 1), "count_per_run": round(v[1] / runs, 1)}
            for k, v in sorted(agg.items(), key=lambda x: -x[1][0])]
    return {"graph": tag, "runs": runs, "threads": threads,
            "total_ms_per_run": round(total / 1e3 / runs, 1), "ops": rows[:15],
            "outputs": {k: float(np.abs(v).mean()) for k, v in out.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="export/e7_cpu_proxy")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.dir, "op_profile.json")

    feeds_path = os.path.join(a.dir, "feeds.npz")
    if not os.path.exists(feeds_path):
        raise SystemExit(
            f"{feeds_path} 不存在。先跑 bench_cpu_proxy.py 并落盘输入张量\n"
            "（该脚本用 --dump-feeds 落盘）。")
    d = np.load(feeds_path, allow_pickle=True)
    res = {}
    # prefix
    feed = {k[7:]: d[k] for k in d.files if k.startswith("prefix_")}
    res["prefix"] = profile_one(os.path.join(a.dir, "prefix_int8.onnx"),
                                feed, a.runs, a.threads, "prefix_int8")
    # denoise
    feed = {k[8:]: d[k] for k in d.files if k.startswith("denoise_")}
    res["denoise"] = profile_one(os.path.join(a.dir, "denoise_int8.onnx"),
                                 feed, a.runs, a.threads, "denoise_int8")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    for g, r in res.items():
        print(f"\n=== {g}（{r['total_ms_per_run']} ms/次，{r['threads']} 线程）===")
        for o in r["ops"]:
            print(f"  {o['op']:24s} {o['ms_per_run']:8.2f} ms  {o['pct']:5.1f}%  "
                  f"×{o['count_per_run']:g}/次")
    print(f"\n已写出 {out}")


if __name__ == "__main__":
    main()
