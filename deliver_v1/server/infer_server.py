#!/usr/bin/env python3
"""infer_server.py —— 笔电侧 VLA 推理服务（D2 路线的服务端）。

与 `ros2_ws/src/vla_nav/vla_nav/vla_bridge_node.py` 的 HTTP 契约**逐字段对齐**：

    POST JSON: {
        "image_bgr": <hex>,       # BGR, H×W×3, uint8
        "h": H, "w": W,
        "scan": [...],            # 激光（车头为 0 逆时针，120 维或原生维）
        "state": [...32],         # [x, y, θ, v, ω] 归一化并 pad 到 32
        "instruction": "..."
    }
    → {"action": [v, ω], "latency_ms": ...}

前向路径与训练/仿真评测**完全相同**（复用工作区代码，不做复制品）：
    build_state / frame_batch / prepare_images / prepare_state / sample_actions

## 运行前提（笔电侧）

    笔电上需有 VLA 工作区 + .venv_smolvla（本包不含 Python 环境）：
        .venv_smolvla/bin/python infer_server.py \
            --project /path/to/VLA --ckpt ../models/ft_detf --port 8000

## 为什么归一化统计从 norm_stats.json 读

训练统计量（st_mean/st_std/act_mean/act_std）存在训练 h5 里（1.6 GB），
包里只带抽出来的 `models/ft_detf/norm_stats.json`（与 SimDemoData 同口径）。
**绝不能现场重算**——真机数据分布与仿真不同，重算等于换了坐标系。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import cv2

# 必须在任何 HF/transformers 导入之前：离线环境下联网重试会把启动卡死几分钟
# （实测：无 HF_HUB_OFFLINE=1 时 HEAD 请求重试 5 次阻塞启动）。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

STATE_DIM = 32
LOCK = threading.Lock()
CHUNK_OUT = 10           # 每次推理返回的动作步数（chunk=50 中取前 K 步开环执行）
ACT_MIN = [-0.35, -1.6]  # 与车侧 clip 口径一致
ACT_MAX = [0.35, 1.6]


def _load_model(project, ckpt_dir, dev):
    sys.path.insert(0, project)
    os.chdir(project)                      # base 模型路径按工作区相对路径解析
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from smolvla_finetune_sim import truncate_action_head

    policy = SmolVLAPolicy.from_pretrained("models/smolvla_base").to(dev)
    cfg = policy.config
    cfg.max_action_dim = 2
    cfg.n_action_steps = 50
    truncate_action_head(policy.model, 2)

    ck = torch.load(os.path.join(ckpt_dir, "policy.pt"), map_location="cpu",
                    weights_only=False)
    miss, unexp = policy.model.load_state_dict(ck["model"], strict=False)
    assert not unexp, f"多余键: {unexp[:5]}"
    policy.eval()
    meta = {k: ck.get(k) for k in ("n_frames", "with_lidar", "with_det",
                                   "det_features_mode", "max_state_dim",
                                   "tokenizer_max_length", "chunk")}
    print(f"[模型] 已载入 {ckpt_dir}（step={ck.get('step')}）"
          f" n_frames={meta['n_frames']} lidar={meta['with_lidar']} "
          f"det={meta['with_det']}({meta['det_features_mode']})")
    print(f"[模型] strict=False 未命中的键 {len(miss)} 个（expected）")
    return policy, meta


class DataShim:
    """SimDemoData 的最小替身：只保留推理需要的归一化统计与 tokenize。"""

    def __init__(self, stats_path, tok_len, dev):
        import torch
        s = json.load(open(stats_path))
        self.st_mean = torch.tensor(s["st_mean"], device=dev)
        self.st_std = torch.tensor(s["st_std"], device=dev)
        self.act_mean = np.array(s["act_mean"], dtype=np.float32)
        self.act_std = np.array(s["act_std"], dtype=np.float32)
        self.tok_len = tok_len
        self.device = dev
        self._tok = None
        print(f"[统计] st_mean[:3]={np.round(s['st_mean'][:3],3).tolist()} "
              f"act_mean={np.round(s['act_mean'],3).tolist()}")

    def tokenize(self, texts):
        import torch
        if self._tok is None:
            from transformers import AutoTokenizer
            # 与 SimDemoData 同一来源（HF 缓存的 fast tokenizer；
            # 本地 base 目录里的慢速 SP 转换需要 sentencepiece，反而不可用）
            from smolvla_sim_data import VLM_NAME
            self._tok = AutoTokenizer.from_pretrained(VLM_NAME)
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
        fixed = [t if t.endswith("\n") else t + "\n" for t in texts]
        enc = self._tok(fixed, padding="max_length", max_length=self.tok_len,
                        truncation=True, return_tensors="pt")
        return (enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device).bool())


def make_handler(policy, data, meta, dev, project, detector="real", config=None,
                 policy_mode="vla"):
    sys.path.insert(0, project)
    import torch
    from smolvla_finetune_sim import IMG_KEYS, STATE_KEY

    max_state_dim = int(meta["max_state_dim"] or STATE_DIM)
    n_frames = int(meta["n_frames"] or 1)
    use_det = bool(meta["with_det"])
    det_mode = str(meta["det_features_mode"] or "none")
    real_det = False
    if use_det and detector == "real":
        # 真机口径感知：robot.yaml 标定 HSV refs → backfill_real 检测器
        # （与训练真机帧 det_feat 的算法**完全相同**——仿真 detect() 的
        # KD-tree 参考色是仿真渲染模型，真机相机图像不匹配，绝不能混用）。
        from sim.perception import features_from_dets  # noqa: F401  (handler 内使用)
        sys.path.insert(0, os.path.join(project, "scripts", "real"))
        import backfill_real as RP
        _refs, _tol, _ovr, _hfov, _cam_h, use_refs, _pitch = RP.load_cfg(config)
        print(f"[感知] 真机口径 detector=real：检测色={list(use_refs.keys())} "
              f"tol={_tol} 覆盖={_ovr} hfov={_hfov} cam_h={_cam_h} "
              f"pitch={_pitch} （robot.yaml: {config}）")
        real_det = True
    elif use_det:
        from sim.perception import target_features  # 仿真口径（仅评测用）

    hier = None
    hq = {"mode": None, "q": []}          # hier 搜索层 chunk 队列（服务端复用）
    if policy_mode == "hier":
        # P18 真机分层混合（E20-hybrid 移植）：检出→LocalPlanner 逼近 + 激光停靠；
        # 未检出→VLA chunk 搜索。参数读 robot.yaml 的 hier: 段（缺省=仿真最优配置）。
        import yaml as _yaml
        _cfg = _yaml.safe_load(open(config)) or {}
        _cam = (_cfg.get("camera") or {})
        from hier_policy import HierRealPolicy
        hier = HierRealPolicy(_cfg.get("hier") or {},
                              mirror=bool(_cam.get("mirror", True)))
        if not (use_det and detector == "real"):
            print("[策略] ⚠ hier 模式需要 detector=real（真机 HSV 检测）——"
                  "当前配置下无 blobs，将退化为纯 VLA 搜索层")
        print(f"[策略] hier 分层混合（mirror={bool(_cam.get('mirror', True))}，"
              f"参数={sorted((_cfg.get('hier') or {}).keys()) or '默认(仿真E20最优)'}）")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):        # 静默逐请求日志
            pass

        def do_POST(self):
            t0 = time.time()
            n = int(self.headers.get("Content-Length", 0))
            try:
                import base64
                req = json.loads(self.rfile.read(n))   # 截断/坏包也走统一 500 路径
                if "jpg_b64" in req:
                    # 车侧 JPEG 全尺寸（q≈80）：payload ~37KB 且检出率无损
                    # （实测 640x480 原始 66.5% vs JPEG q80 68.3%）
                    _buf = np.frombuffer(base64.b64decode(req["jpg_b64"]), np.uint8)
                    img_bgr = cv2.imdecode(_buf, cv2.IMREAD_COLOR)
                    assert img_bgr is not None, "JPEG 解码失败"
                else:
                    _raw = np.frombuffer(bytes.fromhex(req["image_bgr"]), np.uint8)
                    img_bgr = _raw.reshape(int(req["h"]), int(req["w"]), 3)
                h, w = img_bgr.shape[:2]
                img = img_bgr[:, :, ::-1]                       # BGR→RGB（训练口径）
                scan = np.asarray(req["scan"], np.float32)
                st_in = np.asarray(req["state"], np.float32)[:5]  # [x,y,θ,v,ω]
                # 训练口径 state 是 5 维原始量（pad 到 max_state_dim 发生在归一化后），
                # 客户端若按旧契约发 32 维也兼容（只取前 5 维）。
                instr = str(req["instruction"])

                # 感知特征：真机帧必须走 robot.yaml HSV 检测器（与训练 det_feat 同口径）
                det_dist = None
                if use_det and real_det:
                    beam_step = 360.0 / max(1, len(scan))

                    def lidar_at(bdeg, _s=scan, _st=beam_step):
                        if len(_s) == 0:      # 车侧 /scan 未就绪：返回 nan 而非 500
                            return float("nan")
                        i = int(round((-bdeg) % 360.0 / _st)) % len(_s)
                        lo, hi = max(0, i - 1), min(len(_s), i + 2)
                        seg = _s[lo:hi]
                        seg = seg[np.isfinite(seg) & (seg < 12.0)]
                        return float(seg.min()) if seg.size else float("nan")

                    blobs = RP.detect_blobs_bboxes(img_bgr, use_refs, _tol, _ovr,
                                                   _hfov, _cam_h,
                                                   pitch_deg=_pitch)
                    dets = RP.to_detections(blobs, lidar_beam_deg=lidar_at)
                    dfeat = np.asarray(
                        features_from_dets(dets, instr, mode=det_mode), np.float32)
                    # det_dist：指令所指目标的距离，供车侧近距护栏使用。
                    # 正常：单目几何 d = f·cam_h/(r1-horizon)（detect 内已算 d_mono_m）；
                    # [SAT] 目标底沿贴住画面下缘（r1 ≥ H-2）：地面接触点已出画，
                    # 单目严重低估 → 改用车头 ±18° 最小激光距离。
                    # 未检出/指令解析失败：None（车侧自动只用激光）。
                    try:
                        from sim.baselines import parse_instruction
                        _wc, _wcls, _, _ = parse_instruction(instr)
                    except Exception:
                        _wc = None
                    cand = [b for b in blobs if b["color"] == _wc] if _wc else []
                    if cand:
                        b0 = max(cand, key=lambda z: z["n_px"])
                        _x, _y, _bw, _bh = b0["bbox"]
                        r1 = int(_y + _bh)
                        if r1 >= img_bgr.shape[0] - 2 and len(scan) > 0:
                            i0 = int(round((-b0["bearing_deg"]) % 360.0 / beam_step)) % len(scan)
                            seg = scan[max(0, i0 - 6):min(len(scan), i0 + 7)]
                            seg = seg[np.isfinite(seg) & (seg < 12.0)]
                            det_dist = float(seg.min()) if seg.size else None
                        elif np.isfinite(b0["d_mono_m"]):
                            det_dist = float(b0["d_mono_m"])
                elif use_det:
                    dfeat = target_features(img, instr, lidar=scan,
                                            pose=st_in[:3], mode=det_mode)
                    dfeat = np.asarray(dfeat, np.float32)
                else:
                    dfeat = None

                st = np.concatenate([st_in, scan]) if meta["with_lidar"] else st_in
                if dfeat is not None:
                    st = np.concatenate([st, dfeat])

                def _forward():
                    t = torch.from_numpy(st.astype(np.float32)).to(dev)[None]
                    t = (t - data.st_mean) / data.st_std
                    t = torch.nn.functional.pad(t, (0, max_state_dim - t.shape[1]))

                    imgd = {IMG_KEYS[k]: torch.from_numpy(img.astype(np.float32) / 255.0)
                            .permute(2, 0, 1)[None].to(dev) for k in range(n_frames)}
                    images, img_masks = policy.prepare_images(imgd)
                    state_p = policy.prepare_state({STATE_KEY: t})
                    lang_t, lang_m = data.tokenize([instr])
                    with LOCK, torch.no_grad():   # 推理必须 no_grad（否则 numpy() 报错）
                        pred = policy.model.sample_actions(images, img_masks,
                                                           lang_t, lang_m, state_p)
                    # 反归一化 → 物理量，取 chunk 前 K 步（与 chunk_execute_k 设计一致）：
                    # 车侧 10Hz 逐步执行 K 步（约 1s），期间不再请求，网络/推理压力降 K 倍
                    chunk = pred[0].float().cpu().numpy() * data.act_std + data.act_mean
                    k = int(min(CHUNK_OUT, chunk.shape[0]))
                    return np.clip(chunk[:k], ACT_MIN, ACT_MAX)

                if hier is not None:
                    # ---- P18 分层混合仲裁（E20-hybrid 真机移植）----
                    # plan 模式不跑前向（LocalPlanner ~ms 级）；search 模式由
                    # 服务端队列复用 chunk（同仿真 HierVLAPolicy.vla.queue）。
                    _blobs = blobs if (use_det and real_det) else []
                    if hier.wants_search(_blobs, instr, st_in):
                        if hq["mode"] != "search":
                            hq["mode"], hq["q"] = "search", []
                        if hq["q"]:
                            sa = hq["q"].pop(0)
                        else:
                            acts = _forward()
                            sa = (float(acts[0, 0]), float(acts[0, 1]))
                            hq["q"] = [(float(x[0]), float(x[1])) for x in acts[1:]]
                        av, aw, hmode = hier.act(_blobs, scan, st_in, instr,
                                                 search_action=sa)
                    else:
                        if hq["mode"] != "plan":
                            hq["mode"], hq["q"] = "plan", []
                        av, aw, hmode = hier.act(_blobs, scan, st_in, instr)
                    out = {"action": [av, aw], "mode": hmode, "det_dist": det_dist,
                           "latency_ms": round((time.time() - t0) * 1000, 1)}
                    print(f"[req] {w}x{h} {out['latency_ms']}ms mode={hmode} "
                          f"v={av:.2f} w={aw:.2f}", flush=True)
                else:
                    acts = _forward()
                    out = {"action": [float(acts[0, 0]), float(acts[0, 1])],
                           "actions": [[float(x[0]), float(x[1])] for x in acts],
                           "det_dist": det_dist,
                           "latency_ms": round((time.time() - t0) * 1000, 1)}
                    # 每请求一行日志（远程排障用）：尺寸 / 耗时 / 目标检出
                    _hit = bool(use_det and dfeat is not None and float(dfeat[0]) > 0.5)
                    print(f"[req] {w}x{h} {out['latency_ms']}ms "
                          f"det={'Y' if _hit else 'N'}", flush=True)
                self.send_response(200)
            except Exception as e:                        # noqa: BLE001
                out = {"error": f"{type(e).__name__}: {e}"}
                print(f"[req] 异常 {type(e).__name__}: {e}", flush=True)
                self.send_response(500)
            body = json.dumps(out).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="VLA 工作区路径（含 sim/ 与 smolvla_*.py）")
    ap.add_argument("--ckpt", default="../models/ft_detf")
    ap.add_argument("--stats", default="../models/ft_detf/norm_stats.json")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--detector", default="real", choices=["real", "sim"],
                    help="感知口径：real=robot.yaml HSV 检测（真机部署必须）；"
                         "sim=仿真调色板检测（仅离线评测）")
    ap.add_argument("--policy", default="vla", choices=["vla", "hier"],
                    help="vla=纯模型（原行为）；hier=P18 分层混合仲裁"
                         "「可见即规划，不可见即模型」（需 detector=real）")
    ap.add_argument("--chunk-out", type=int, default=10,
                    help="每次推理返回并开环执行的动作步数 K（1=逐步重推理，"
                         "50=全chunk开环；用于复合误差 vs 请求压力的扫描实验）")
    ap.add_argument("--config", default=None,
                    help="robot.yaml 路径（detector=real 时必读；默认 <project>/deliver_v1/config/robot.yaml）")
    a = ap.parse_args()
    if a.config is None:
        a.config = os.path.join(a.project, "deliver_v1", "config", "robot.yaml")
    global CHUNK_OUT
    CHUNK_OUT = max(1, min(int(a.chunk_out), 50))
    print(f"[配置] chunk_out={CHUNK_OUT}（每次推理开环执行 {CHUNK_OUT} 步）")

    here = os.path.dirname(os.path.abspath(__file__))
    a.ckpt = a.ckpt if os.path.isabs(a.ckpt) else os.path.normpath(os.path.join(here, a.ckpt))
    a.stats = a.stats if os.path.isabs(a.stats) else os.path.normpath(os.path.join(here, a.stats))

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    policy, meta = _load_model(a.project, a.ckpt, dev)
    data = DataShim(a.stats, int(meta["tokenizer_max_length"] or 200), dev)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(
        policy, data, meta, dev, a.project, detector=a.detector, config=a.config,
        policy_mode=a.policy))
    print(f"[服务] http://{a.host}:{a.port}/infer  设备={dev}  策略={a.policy}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
