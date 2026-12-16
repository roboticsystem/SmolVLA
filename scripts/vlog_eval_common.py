"""Vlog 评测公共并行执行器（E22–E24 脚本共用；逐格 checkpoint/resume）。"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.vlog import VLOG_WANT, VlogEnv, make_vlog_policy  # noqa: E402

KEYS = ("FrontTCR", "front_rate", "face_vis_rate", "raw_face_clip_rate",
        "delivered_clip_rate", "composition_pass_rate", "usable_clip_rate",
        "view_pitch_err_deg", "pitch_before_deg", "pitch_after_deg",
        "face_center_err", "face_scale_err", "valid_area_frac", "TCR",
        "err_mean", "err_std", "bearing_mean_deg", "vis_rate",
        "in_band_rate", "n_loss", "rec_ms_median", "rec_ms_p90",
        "n_collide", "wrong_sel_rate", "sel_steps", "init_sel_correct",
        "switches")


def run_one(task):
    policy, scenario, seed, max_steps, aug = task
    # 构造时内部已用本 seed reset 过一次；直接复用其观测，避免重复 reset/BFS
    env = VlogEnv(seed=int(seed), scenario=scenario, max_steps=max_steps,
                  camera_augment=aug)
    obs = env._last_obs
    pol = make_vlog_policy(policy)
    pol.reset(env)
    pol.v_max = float(env.cfg["v_max"]) * pol.v_frac
    pol.w_max = float(env.cfg["w_max"])
    while True:
        a = pol.act(obs, env)
        obs, _r, done, _info = env.step(a)
        if done:
            break
    m = env.metrics()
    st = pol.get_stats() if hasattr(pol, "get_stats") else {}
    m = {k: float(v) if isinstance(v, (int, float, np.floating)) else v
         for k, v in m.items()}
    m["switches"] = float(st.get("switches", 0))
    m.update({"seed": int(seed), "policy": policy, "scenario": scenario})
    return m


def _agg(rows):
    agg = {}
    for k in KEYS:
        vals = [r[k] for r in rows if k in r]
        if vals:
            agg[k] = float(np.mean(vals))
            agg[k + "_sd"] = float(np.std(vals))
    return agg


def evaluate(policies, scenarios, episodes=20, seed_base=5000, stride=19,
             max_steps=600, camera_augment=0.25, workers=8, verbose=True,
             out="", md="", resume=False):
    t0 = time.time()
    out_data = {}
    if resume and out and os.path.exists(out):
        try:
            out_data = json.load(open(out))
            if verbose:
                print(f"[resume] loaded {len(out_data)} cells from {out}",
                      flush=True)
        except Exception:
            out_data = {}
    ctx = get_context("fork") if workers > 1 else None
    pool = ctx.Pool(int(workers)) if workers > 1 else None
    total_eps = 0
    try:
        for sc in scenarios:
            for pol in policies:
                key = f"{pol}|{sc}"
                seeds_all = [seed_base + i * stride for i in range(episodes)]
                prev = out_data.get(key, {}).get("rows", []) if resume else []
                have = {int(r["seed"]) for r in prev}
                if resume and all(s in have for s in seeds_all):
                    if verbose:
                        print(f"[skip] {key} already has {episodes} rows",
                              flush=True)
                    continue
                need = [s for s in seeds_all if s not in have]
                tasks = [(pol, sc, s, max_steps, camera_augment) for s in need]
                tc = time.time()
                if pool is not None:
                    rs = pool.map(run_one, tasks, chunksize=1)
                else:
                    rs = [run_one(t) for t in tasks]
                total_eps += len(rs)
                new_seeds = {int(x["seed"]) for x in rs}
                rs_all = [r for r in prev if int(r["seed"]) not in new_seeds] + rs
                agg = _agg(rs_all)
                out_data[key] = {
                    "agg": agg,
                    "rows": sorted(rs_all, key=lambda x: x["seed"]),
                    "config": {"policy": pol, "scenario": sc,
                               "episodes": episodes, "seed_base": seed_base,
                               "stride": stride, "max_steps": max_steps,
                               "want_dist": VLOG_WANT,
                               "camera_augment": camera_augment},
                }
                if verbose:
                    print(f"[cell] {key} n={len(rs_all)} {time.time()-tc:.0f}s "
                          f"Ftcr={agg.get('FrontTCR', 0):.3f} "
                          f"comp={agg.get('composition_pass_rate', 0):.3f} "
                          f"wrong={agg.get('wrong_sel_rate', 0):.3f}",
                          flush=True)
                if out:
                    d = os.path.dirname(out)
                    if d:
                        os.makedirs(d, exist_ok=True)
                    with open(out, "w") as f:
                        json.dump(out_data, f, indent=2, ensure_ascii=False)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    if verbose:
        print(f"=== Vlog eval: {total_eps} episodes, {workers} workers, "
              f"{time.time() - t0:.1f}s ===")
        cols = [("FrontTCR", "Ftcr"), ("front_rate", "front"),
                ("composition_pass_rate", "comp"),
                ("view_pitch_err_deg", "vpitch"),
                ("valid_area_frac", "valid"),
                ("wrong_sel_rate", "wrong"), ("switches", "sw"),
                ("n_collide", "coll"), ("vis_rate", "vis"),
                ("in_band_rate", "band")]
        hdr = "%-13s %-11s " % ("policy", "scenario") + " ".join(
            "%7s" % h for _, h in cols) + "  n"
        print(hdr)
        for key in sorted(out_data):
            a = out_data[key]["agg"]
            pol, sc = key.split("|")
            line = "%-13s %-11s " % (pol, sc)
            for k, _h in cols:
                line += " %7.2f" % (a.get(k, float("nan")))
            line += " %3d" % len(out_data[key]["rows"])
            print(line)
    if out and not os.path.exists(out):
        d = os.path.dirname(out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(out, "w") as f:
            json.dump(out_data, f, indent=2, ensure_ascii=False)
        if verbose:
            print("已写入", out)
    if md and isinstance(md, str) and md.endswith(".md"):
        lines = ["# Vlog 结果", "",
                 f"episodes={episodes}, seed_base={seed_base}, stride={stride}, "
                 f"max_steps={max_steps}, camera_augment={camera_augment}", "",
                 "| policy | scenario | FrontTCR | front_rate | composition | "
                 "view_pitch_err | valid | wrong_sel | switches | collide | "
                 "vis_rate | in_band | n |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in sorted(out_data):
            a = out_data[key]["agg"]
            pol, sc = key.split("|")
            lines.append(
                "| %s | %s | %.3f | %.3f | %.3f | %.2f | %.3f | %.3f | %.1f | "
                "%.0f | %.3f | %.3f | %d |" % (
                    pol, sc, a.get("FrontTCR", 0), a.get("front_rate", 0),
                    a.get("composition_pass_rate", 0),
                    a.get("view_pitch_err_deg", 0),
                    a.get("valid_area_frac", 0), a.get("wrong_sel_rate", 0),
                    a.get("switches", 0), a.get("n_collide", 0),
                    a.get("vis_rate", 0), a.get("in_band_rate", 0),
                    len(out_data[key]["rows"])))
        d = os.path.dirname(md)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(md, "w") as f:
            f.write("\n".join(lines) + "\n")
        if verbose:
            print("已写入", md)
    return out_data
