#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""**E7 板载前代理**：ARM64 CPU 侧 ONNX 延迟 / 吞吐 / 量化保真度基准。

背景（`docs/04_部署/部署可行性评估.md` §3）：
真正的板载结论需要 RDK-X3（地平线 BPU + OpenExplorer 工具链），当前不可得。
本机是 **aarch64（GB10 Grace）**，与 RDK-X3 的 Cortex-A53 **同为 ARM64**，
因此可做「ARM64 CPU 代理」：绝对数字**不能**当成板载实测，但能回答上板前
必须回答的两个问题——

    ① 裁剪 + 步数蒸馏后的 4 层 × 1 步模型，在 ARM64 CPU 上单次推理多少毫秒、
       p95 多少、能否维持 10 Hz 控制频率？
    ② 动态 INT8（weight-only，per-channel）相对 FP32 的动作保真度与加速比？

与既有产物的分工：
- `scripts/deploy/smolvla_benchmark.py`：GPU 上教师模型的**组件级**耗时（相对占比）
- `scripts/deploy/smolvla_export_deploy.py`：结构（层数/步数）+ ONNX 算子普查
- 本脚本：**固定结构（4×1）**，换执行后端（CPU EP，1 / 4 线程）与精度（FP32 / INT8）

用法：
    python scripts/deploy/bench_cpu_proxy.py \
        --student-dir export/deploy_cpu4 --threads 1,4 --runs 30
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, "scripts", "deploy"), os.path.join(ROOT, "scripts", "train")):
    sys.path.insert(0, p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

from lerobot.policies.common.vla_utils import make_att_2d_masks  # noqa: E402
from smolvla_distill_joint import CKPT, prune_layers  # noqa: E402
from smolvla_export_onnx import PrefixGraph, VisionMaskPatch  # noqa: E402


class PrefixGraphF32(nn.Module):
    """与 `smolvla_export_onnx.PrefixGraph` 等价，只把位置编号的 CumSum 输入转 float。

    原图同样残留 `CumSum(bool)`（`pos = cumsum(pad) - 1`），ORT 拒绝加载。
    """

    def __init__(self, fm):
        super().__init__()
        self.fm = fm

    def forward(self, image, img_mask, lang_tokens, lang_masks, state):
        embs, pad, att = self.fm.embed_prefix(
            [image], [img_mask], lang_tokens, lang_masks, state=state)
        a = make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad.float(), dim=1).long() - 1
        _, pkv = self.fm.vlm_with_expert.forward(
            attention_mask=a, position_ids=pos, past_key_values=None,
            inputs_embeds=[embs, None], use_cache=True,
        )
        flat = []
        for layer in pkv.layers:
            flat += [layer.keys, layer.values]
        return tuple(flat)


class DenoiseGraphF32(nn.Module):
    """与 `smolvla_export_onnx.DenoiseGraph` 数值等价，但去掉 ONNX CumSum 的 bool 输入。

    原图在 ORT CPU EP 报 `Type 'tensor(bool)' ... operator (CumSum) is invalid`：
    `torch.cumsum(bool)` 在 PyTorch 里合法（内部提升），导出后却把 bool 留在图上，
    而 ONNX 的 CumSum 只接受数值张量。显式 `.float().long()` 后数值不变。
    """

    def __init__(self, fm, num_layers):
        super().__init__()
        self.fm = fm
        self.num_layers = num_layers

    def forward(self, x_t, timestep, prefix_pad_masks, *kv):
        pairs = [(kv[2 * i], kv[2 * i + 1]) for i in range(self.num_layers)]
        return self.denoise(x_t, timestep, prefix_pad_masks,
                            DynamicCache(ddp_cache_data=pairs))

    def denoise(self, x_t, timestep, prefix_pad_masks, cache):
        fm = self.fm
        suffix_embs, suffix_pad_masks, suffix_att_masks = fm.embed_suffix(x_t, timestep)
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(
            suffix_pad_masks.float(), dim=1).long() - 1

        outs, _ = fm.vlm_with_expert.forward(
            attention_mask=full_att, position_ids=position_ids,
            past_key_values=cache, inputs_embeds=[None, suffix_embs], use_cache=True,
        )
        suffix_out = outs[1][:, -fm.config.chunk_size:]
        return fm.action_out_proj(suffix_out.to(dtype=torch.float32))


def load_student(student_dir, layers, steps=1):
    """构造 4×1 学生。

    有蒸馏权重（`expert.pt`）就用蒸馏权重；没有则退到**教师前 N 层**做结构代理。
    两者在本基准关心的量（体积 / CPU 延迟 / INT8 保真度）上只差权重数值，
    但论文里必须写清用的是哪一种 —— `weights` 字段会记录。
    """
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    teacher = SmolVLAPolicy.from_pretrained(CKPT).eval()
    student = copy.deepcopy(teacher)
    if layers != teacher.model.vlm_with_expert.num_vlm_layers:
        prune_layers(student, layers)
    ck = os.path.join(student_dir, "expert.pt")
    if os.path.exists(ck):
        sd = torch.load(ck, map_location="cpu")
        student.model.vlm_with_expert.lm_expert.load_state_dict(sd["expert"])
        student.model.action_out_proj.load_state_dict(sd["action_out_proj"])
        steps = int(sd["steps"])
        weights = "distilled"
    else:
        weights = "teacher_prefix(结构代理，未做步数蒸馏)"
    # ONNX CPU EP 不支持 bf16 权重：FP32 代理必须显式转 float32 并搬到 CPU
    student = student.float().to("cpu").eval()
    return student, steps, weights


def stats(ts):
    a = np.asarray(ts, dtype=float)
    return {"mean_ms": round(float(a.mean()), 1),
            "p50_ms": round(float(np.percentile(a, 50)), 1),
            "p95_ms": round(float(np.percentile(a, 95)), 1),
            "min_ms": round(float(a.min()), 1), "n": int(a.size)}


def bench_session(sess, feed, runs, warmup=5):
    for _ in range(warmup):
        sess.run(None, feed)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, feed)
        ts.append((time.perf_counter() - t0) * 1e3)
    return stats(ts)


def make_session(path, threads):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def export_fp32(student, num_layers, out_dir):
    cfg, fm = student.config, student.model
    h = w = cfg.resize_imgs_with_padding[1]
    image = torch.randn(1, 3, h, w)
    img_mask = torch.ones(1, dtype=torch.bool)
    lang = torch.zeros(1, cfg.tokenizer_max_length, dtype=torch.long)
    lang_m = torch.ones(1, cfg.tokenizer_max_length, dtype=torch.bool)
    state = torch.randn(1, cfg.max_state_dim)
    x_t = torch.randn(1, cfg.chunk_size, cfg.max_action_dim)
    ts = torch.tensor([0.5])

    pg = PrefixGraphF32(fm).eval()
    dg = DenoiseGraphF32(fm, num_layers).eval()
    with torch.no_grad():
        embs, pad, att = fm.embed_prefix([image], [img_mask], lang, lang_m, state=state)
        _, pkv = fm.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(pad, att),
            position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
            inputs_embeds=[embs, None], use_cache=True,
        )
        flat = []
        for layer in pkv.layers:
            flat += [layer.keys, layer.values]
        kv_ref = pg(image, img_mask, lang, lang_m, state)
        v_ref = dg(x_t, ts, pad, *flat)

    p_path = os.path.join(out_dir, "prefix_fp32.onnx")
    d_path = os.path.join(out_dir, "denoise_fp32.onnx")
    with VisionMaskPatch():
        torch.onnx.export(
            pg, (image, img_mask, lang, lang_m, state), p_path,
            input_names=["image", "img_mask", "lang_tokens", "lang_masks", "state"],
            output_names=[f"kv_{i}" for i in range(len(flat))],
            opset_version=14, do_constant_folding=False, dynamic_axes=None, dynamo=False,
        )
    torch.onnx.export(
        dg, (x_t, ts, pad, *flat), d_path,
        input_names=["x_t", "timestep", "prefix_pad_masks"] + [f"kv_{i}" for i in range(len(flat))],
        output_names=["v_t"],
        opset_version=11, do_constant_folding=True, dynamic_axes=None, dynamo=False,
    )
    feeds = {
        "prefix": {"image": image.numpy(), "img_mask": img_mask.numpy(),
                   "lang_tokens": lang.numpy(), "lang_masks": lang_m.numpy(),
                   "state": state.numpy()},
        "denoise": {"x_t": x_t.numpy(), "timestep": ts.numpy(),
                    "prefix_pad_masks": pad.numpy(),
                    **{f"kv_{i}": t.numpy() for i, t in enumerate(flat)}},
    }
    n_cum, n_sc = fix_export_quirks(p_path)
    d_cum, d_sc = fix_export_quirks(d_path)
    print(f"  prefix 图修复: CumSum(bool) {n_cum} / ScatterND {n_sc}；"
          f"denoise 图修复: CumSum(bool) {d_cum} / ScatterND {d_sc}")
    refs = {"kv": [t.double().numpy() for t in kv_ref],
            "v": v_ref.double().numpy()}
    # 供 profile_ops_cpu.py 复用的输入张量（前缀 `prefix_` / `denoise_` 区分两张图）
    np.savez(os.path.join(out_dir, "feeds.npz"),
             **{f"prefix_{k}": v for k, v in feeds["prefix"].items()},
             **{f"denoise_{k}": v for k, v in feeds["denoise"].items()})
    return p_path, d_path, feeds, refs


def fix_export_quirks(path):
    """修复导出器在 ORT CPU EP 上的两类已知不合法：
        ① `CumSum(bool)`：PyTorch 允许 bool 累加（内部提升），ONNX 不允许
           → 在 CumSum 输入前插 Cast(int64)；
        ② `ScatterND` 的 data/updates 类型不一致（视觉塔位置编码）：
           data 是 float32 零张量、updates 是 int64 位置编号，输出要当 Gather 索引
           → 把 data 转成 updates 的类型，保持下游 int64 语义。
    返回 (cumsum 修复数, scatternd 修复数)。
    """
    import onnx
    from onnx import TensorProto, helper

    m = onnx.load(path, load_external_data=False)
    mi = onnx.shape_inference.infer_shapes(m)
    tmap = {}
    for vi in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output):
        tmap[vi.name] = vi.type.tensor_type.elem_type

    out, n_cum, n_sc = [], 0, 0
    for i, n in enumerate(m.graph.node):
        if n.op_type == "CumSum" and n.input:
            if tmap.get(n.input[0]) == TensorProto.BOOL:
                cname = f"cast_cum_{i}"
                out.append(helper.make_node("Cast", [n.input[0]], [cname],
                                            to=TensorProto.INT64, name=cname + "_node"))
                n.input[0] = cname
                n_cum += 1
        if n.op_type == "ScatterND" and len(n.input) >= 3:
            dt, ut = tmap.get(n.input[0]), tmap.get(n.input[2])
            if dt is not None and ut is not None and dt != ut:
                cname = f"cast_data_{i}"
                out.append(helper.make_node("Cast", [n.input[0]], [cname],
                                            to=ut, name=cname + "_node"))
                n.input[0] = cname
                n_sc += 1
        out.append(n)
    if n_cum or n_sc:
        del m.graph.node[:]
        m.graph.node.extend(out)
        onnx.save(m, path)
    return n_cum, n_sc


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", default="export/deploy_cpu4")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--out-dir", default="export/e7_cpu_proxy")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    print(f"平台: {platform.machine()} | {os.cpu_count()} 核 | torch {torch.__version__}")
    student, steps, weights = load_student(a.student_dir, a.layers)
    print(f"学生: {a.layers} 层 × {steps} 步（float32）；权重来源: {weights}")

    print("\n=== ① 导出 FP32 ONNX（CumSum bool 修复）===")
    p_path, d_path, feeds, refs = export_fp32(student, a.layers, a.out_dir)
    print(f"  prefix  {os.path.getsize(p_path)/1024**2:.1f} MiB")
    print(f"  denoise {os.path.getsize(d_path)/1024**2:.1f} MiB")

    print("\n=== ② FP32 ORT 与 PyTorch 数值自检 ===")
    sp0 = make_session(p_path, 4)
    got_kv = sp0.run(None, feeds["prefix"])
    d_kv = max(float(np.abs(np.asarray(g, np.float64) - r).max())
               for g, r in zip(got_kv, refs["kv"]))
    fd = dict(feeds["denoise"])
    for i, t in enumerate(got_kv):
        fd[f"kv_{i}"] = t
    sd0 = make_session(d_path, 4)
    got_v = sd0.run(None, fd)[0]
    d_v = float(np.abs(np.asarray(got_v, np.float64) - refs["v"]).max())
    print(f"  KV  max|Δ| = {d_kv:.3e}   v_t max|Δ| = {d_v:.3e}  cos = {cosine(got_v, refs['v']):.6f}")
    del sp0, sd0

    print("\n=== ③ 动态 INT8（weight-only, per-channel）===")
    from onnxruntime.quantization import QuantType, quantize_dynamic

    p_q = os.path.join(a.out_dir, "prefix_int8.onnx")
    d_q = os.path.join(a.out_dir, "denoise_int8.onnx")
    quantize_dynamic(p_path, p_q, weight_type=QuantType.QInt8, per_channel=True)
    quantize_dynamic(d_path, d_q, weight_type=QuantType.QInt8, per_channel=True)
    print(f"  prefix  {os.path.getsize(p_q)/1024**2:.1f} MiB")
    print(f"  denoise {os.path.getsize(d_q)/1024**2:.1f} MiB")

    result = {
        "platform": platform.machine(), "cores": os.cpu_count(),
        "torch": torch.__version__, "onnxruntime": __import__("onnxruntime").__version__,
        "layers": a.layers, "student_steps": steps, "weights": weights,
        "runs": a.runs,
        "numerics": {"kv_max_abs_delta": d_kv, "v_max_abs_delta": d_v,
                     "v_cos": cosine(got_v, refs["v"])},
        "size_mib": {"prefix_fp32": round(os.path.getsize(p_path)/1024**2, 1),
                     "prefix_int8": round(os.path.getsize(p_q)/1024**2, 1),
                     "denoise_fp32": round(os.path.getsize(d_path)/1024**2, 1),
                     "denoise_int8": round(os.path.getsize(d_q)/1024**2, 1)},
        "threads": {},
    }

    for th in [int(x) for x in a.threads.split(",")]:
        print(f"\n=== ④ {th} 线程 ===")
        row = {}
        fp32_ref = {}
        for tag, path, key in (("prefix_fp32", p_path, "prefix"),
                               ("prefix_int8", p_q, "prefix"),
                               ("denoise_fp32", d_path, "denoise"),
                               ("denoise_int8", d_q, "denoise")):
            sess = make_session(path, th)
            st = bench_session(sess, feeds[key], a.runs)
            if tag.endswith("fp32"):
                fp32_ref[key] = sess.run(None, feeds[key])
            else:
                got = sess.run(None, feeds[key])
                if key == "denoise":
                    st["cos_vs_fp32"] = cosine(got[0], fp32_ref[key][0])
                    st["max_abs_delta_vs_fp32"] = float(np.abs(
                        np.asarray(got[0], np.float32) - np.asarray(fp32_ref[key][0], np.float32)).max())
                else:
                    st["cos_vs_fp32"] = cosine(got[0], fp32_ref[key][0])
            row[tag] = st
            print(f"  {tag:14s} mean {st['mean_ms']:8.1f}  p50 {st['p50_ms']:8.1f}  "
                  f"p95 {st['p95_ms']:8.1f} ms"
                  + (f"   cos {st['cos_vs_fp32']:.6f}" if "cos_vs_fp32" in st else ""))
            del sess

        # 端到端：一次推理 = prefix 1 次 + denoise 1 步（部署口径 4×1）
        sess_p = make_session(p_path, th)
        sess_d = make_session(d_path, th)
        fd = dict(feeds["denoise"])

        def once():
            kv = sess_p.run(None, feeds["prefix"])
            for i, t in enumerate(kv):
                fd[f"kv_{i}"] = t
            return sess_d.run(None, fd)

        for _ in range(3):
            once()
        ts = []
        for _ in range(a.runs):
            t0 = time.perf_counter()
            once()
            ts.append((time.perf_counter() - t0) * 1e3)
        row["end2end_fp32"] = stats(ts)
        row["end2end_fp32"]["hz"] = round(1000 / row["end2end_fp32"]["mean_ms"], 2)
        print(f"  {'end2end_fp32':14s} mean {row['end2end_fp32']['mean_ms']:8.1f}  "
              f"p95 {row['end2end_fp32']['p95_ms']:8.1f} ms  "
              f"≈ {row['end2end_fp32']['hz']:.2f} Hz")
        del sess_p, sess_d
        result["threads"][str(th)] = row

    out = os.path.join(a.out_dir, "bench.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n已写出 {out}")


if __name__ == "__main__":
    main()
