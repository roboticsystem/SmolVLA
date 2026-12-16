#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E22 · Vlog 正面跟拍：正面取位 / 构图纠正 / 上界对照的并行评测。"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.vlog_eval_common import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="E22 Vlog 正面跟拍评测")
    ap.add_argument("--policies", default="vlog_rear,vlog_front,vlog_front_view,vlog_full,vlog_oracle")
    ap.add_argument("--scenarios", default="front_walk,front_turn,vlog_narrow,vlog_light")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--stride", type=int, default=19)
    ap.add_argument("--camera-augment", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="export/vlog_front.json")
    ap.add_argument("--md", default="export/vlog_front.md")
    a = ap.parse_args()
    evaluate(a.policies.split(","), a.scenarios.split(","),
             episodes=a.episodes, seed_base=a.seed_base, stride=a.stride,
             max_steps=a.max_steps, camera_augment=a.camera_augment,
             workers=a.workers, out=a.out, md=a.md, resume=a.resume)


if __name__ == "__main__":
    main()
