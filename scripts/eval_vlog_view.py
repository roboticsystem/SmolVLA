#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E24 · 低机位电子平视与构图纠正：原始 vs 数字俯仰/构图 vs 联合。"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.vlog_eval_common import evaluate  # noqa: E402
from sim.vlog_view import selftest as view_selftest  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="E24 Vlog 电子平视/构图评测")
    ap.add_argument("--policies",
                    default="vlog_front,vlog_front_view,vlog_full,vlog_oracle")
    ap.add_argument("--scenarios", default="front_walk,front_turn,vlog_narrow,vlog_light")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--stride", type=int, default=19)
    ap.add_argument("--camera-augment", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="export/vlog_view.json")
    ap.add_argument("--md", default="export/vlog_view.md")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        view_selftest()
        return
    evaluate(a.policies.split(","), a.scenarios.split(","),
             episodes=a.episodes, seed_base=a.seed_base, stride=a.stride,
             max_steps=a.max_steps, camera_augment=a.camera_augment,
             workers=a.workers, out=a.out, md=a.md, resume=a.resume)


if __name__ == "__main__":
    main()
