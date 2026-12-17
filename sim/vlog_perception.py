"""Vlog 正面跟拍感知：多人检测、属性指令解析、外观+时空记忆 ReID（D2）。

设计原则
--------
- **只用图像/激光/里程计观测**，不读环境真值（`gt_*` 仅用于评测）。
- 外观是**合成调色板**（上衣/下装颜色 + 头/发/肤色结构），对应真机上的轻量
  行人检测 + 外观重识别；不做真实人脸身份认证，不采集/存储生物特征。
- 正面/背面/侧面由渲染出的头部肤色-头发比例判别，是图像可观测任务；
  遮挡/丢检时由世界坐标记忆 + 速度外推重捕获。
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .sensors import (CAMERA_HEIGHT, CAMERA_HFOV_DEG, VLOG_COLORS, VLOG_HAIR_RGB,
                      VLOG_SKIN_RGB)

COLOR_CN = {
    "red": "红色", "blue": "蓝色", "green": "绿色",
    "yellow": "黄色", "purple": "紫色", "cyan": "青色",
}
CN_COLOR = {v: k for k, v in COLOR_CN.items()}
PALETTE = list(VLOG_COLORS.keys())
PALETTE_RGB = np.array([VLOG_COLORS[k] for k in PALETTE], dtype=np.float64)


def _rgb_to_hsv(rgb: np.ndarray):
    """向量化 RGB(0..255) → H(0..360), S(0..1), V(0..1)。"""
    x = np.asarray(rgb, dtype=np.float64) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = np.max(x, axis=-1)
    mn = np.min(x, axis=-1)
    d = mx - mn
    s = np.where(mx > 1e-9, d / np.maximum(mx, 1e-9), 0.0)
    h = np.zeros_like(mx)
    nz = d > 1e-9
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & (mx == b) & ~rm & ~gm
    h = np.where(rm, ((g - b) / np.maximum(d, 1e-9)) % 6.0, h)
    h = np.where(gm, (b - r) / np.maximum(d, 1e-9) + 2.0, h)
    h = np.where(bm, (r - g) / np.maximum(d, 1e-9) + 4.0, h)
    h = (h * 60.0) % 360.0
    return h, s, mx


def _hue_dist(h, ref):
    d = np.abs(h - ref)
    return np.minimum(d, 360.0 - d)


def generate_instruction(appearance: dict) -> str:
    """由目标外观生成自然语言/属性指令（模板与 `parse_instruction` 对称）。"""
    up = COLOR_CN.get(appearance.get("upper", "blue"), "蓝色")
    lo = COLOR_CN.get(appearance.get("lower", "green"), "绿色")
    return f"跟拍穿{up}上衣、{lo}裤子的人"


def parse_instruction(instruction: str):
    """解析属性指令，返回 `{"upper": color, "lower": color}` 或 None。"""
    s = str(instruction or "")
    colors = "|".join(CN_COLOR.keys())
    mu = re.search(rf"({colors})(?:色)?(?:上衣|衣服)", s)
    ml = re.search(rf"({colors})(?:色)?(?:裤子|下装|裤)", s)
    if mu and ml:
        return {"upper": CN_COLOR[mu.group(1)], "lower": CN_COLOR[ml.group(1)]}
    # 也支持「上蓝下黄」这类简化写法
    m = re.search(r"上(红|蓝|绿|黄|紫|青)下(红|蓝|绿|黄|紫|青)", s)
    if m:
        cmap = {"红": "red", "蓝": "blue", "绿": "green", "黄": "yellow",
                "紫": "purple", "青": "cyan"}
        return {"upper": cmap[m.group(1)], "lower": cmap[m.group(2)]}
    return None


@dataclass
class VlogDetection:
    """一个可部署感知得到的行人检测（不含真值）。"""
    bbox: tuple                 # (c0, r0, c1, r1) 像素半开区间
    bearing: float              # 相对车头方位角（弧度，右正）
    dist: float                 # 单目底边接地测距（米）
    upper: str                  # 上衣颜色键
    lower: str                  # 下装颜色键
    front: str                  # "front" / "side" / "back"
    front_score: float          # 头部肤色占（肤+发）比例
    head_clipped: bool          # 头顶被画面上沿裁切
    height_est: float           # 估计身高（米，头顶被裁时用先验）
    n_px: int                   # 掩码像素数
    side_sign: float = 0.0      # 侧面时脸在哪一侧（-1/0/1，图像右正）
    ctrl_xy: np.ndarray = None  # 由 pose+bearing+dist 推算的世界坐标（米）
    track_id: int = -1

    def appearance(self):
        return {"upper": self.upper, "lower": self.lower}


def detect_persons(img, hfov_deg: float = CAMERA_HFOV_DEG,
                   cam_h: float = CAMERA_HEIGHT, min_area: int = 55):
    """从第一人称 RGB 图检测全部 Vlog 人物，返回 `list[VlogDetection]`。

    步骤：
    1. HSV 阈值 + 调色板色相分类 → 上衣/下装/皮肤/头发像素掩码；
    2. 连通域（衣物+皮肤+头发）→ 候选包围盒；
    3. 纵向结构校验（头部在上、上衣/下装分带、上/下装颜色不同）过滤家具；
    4. 由底边行号反推距离、由肤色/头发比例判别正/侧/背面。
    """
    img = np.asarray(img)
    H, W = img.shape[:2]
    h, s, v = _rgb_to_hsv(img)
    palette_hues = []
    for k in PALETTE:
        rgb = np.array(VLOG_COLORS[k], dtype=np.float64) / 255.0
        hh, _, _ = _rgb_to_hsv((rgb * 255.0)[None, :])
        palette_hues.append(float(hh[0]))
    palette_hues = np.array(palette_hues)

    skin_h, _, _ = _rgb_to_hsv(np.array(VLOG_SKIN_RGB, dtype=np.float64)[None, :] * 1.0)
    hair_h, _, _ = _rgb_to_hsv(np.array(VLOG_HAIR_RGB, dtype=np.float64)[None, :] * 1.0)
    skin_hue = float(skin_h[0])
    hair_hue = float(hair_h[0])

    skin = (np.abs(((h - skin_hue + 180.0) % 360.0) - 180.0) <= 22.0) & \
           (s >= 0.20) & (s <= 0.62) & (v >= 0.20) & (v <= 0.96)
    hair = (np.abs(((h - hair_hue + 180.0) % 360.0) - 180.0) <= 42.0) & \
           (s <= 0.50) & (v <= 0.32) & (v >= 0.015)
    # 衣物：较高饱和度 + 接近调色板色相（先排除皮肤像素）
    dmat = np.stack([_hue_dist(h, ph) for ph in palette_hues], axis=-1)
    near = np.argmin(dmat, axis=-1)
    near_d = np.min(dmat, axis=-1)
    cloth = (s >= 0.34) & (v >= 0.10) & (near_d <= 32.0) & (~skin)
    # 皮肤高饱和时优先当衣物（黄/红衣服接近肤色相）——仅当明显高饱和且不在头部才处理，
    # 这里按像素阈值：s>=0.62 时 skin 已为 False，自动落入 cloth。
    color_idx = np.where(cloth, near, -1)
    head_mask = skin | hair

    lab_h, nh = ndi.label(head_mask, structure=np.ones((3, 3), dtype=int))
    if nh == 0:
        return []
    objs_h = ndi.find_objects(lab_h)
    f = (W / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
    horizon = H / 2.0
    cx_img = (W - 1) / 2.0
    dets = []
    for k, sl in enumerate(objs_h, start=1):
        if sl is None:
            continue
        hr0, hr1 = sl[0].start, sl[0].stop
        hc0, hc1 = sl[1].start, sl[1].stop
        hh, hw = hr1 - hr0, hc1 - hc0
        if hw < 2 or hh < 2 or hh > 0.35 * H or hw > 0.25 * W:
            continue
        head_comp = (lab_h[hr0:hr1, hc0:hc1] == k)
        if int(head_comp.sum()) < 4:
            continue
        h_skin = int(skin[hr0:hr1, hc0:hc1].sum())
        h_hair = int(hair[hr0:hr1, hc0:hc1].sum())
        if h_skin + h_hair < 4:
            continue
        head_cx = float(hc0 + hc1 - 1) * 0.5
        # 人体宽度 ≈ 2.78 × 头宽（渲染几何：头宽 = 0.36 × 体宽）
        hw_exp = max(float(hw), 3.0)
        hw_est = max(hw_exp, 4.0) if hr0 > 0 else max(hw_exp, 3.0)
        col_lo = max(0, int(np.floor(head_cx - 1.75 * hw_est)))
        col_hi = min(W, int(np.ceil(head_cx + 1.75 * hw_est)) + 1)
        if col_hi - col_lo < 3:
            continue
        # 自头底向下找连续衣物行（跳过颈部小间隙）
        search0 = hr1 - 2
        max_gap = max(2, int(np.ceil(0.25 * hh)))
        row_thr = max(2, int(0.20 * (col_hi - col_lo)))
        run_rows = []
        started = False
        gap = 0
        top_y = None
        bot_y = None
        for r in range(max(0, search0), H):
            row_cloth = color_idx[r, col_lo:col_hi] >= 0
            cnt = int(row_cloth.sum())
            if cnt >= row_thr:
                if not started:
                    started = True
                    top_y = r
                run_rows.append(r)
                bot_y = r
                gap = 0
            else:
                if started:
                    gap += 1
                    if gap > max_gap:
                        break
                else:
                    if (r - hr1) > max_gap + max(4, int(0.3 * hh)):
                        break
        if not started or top_y is None or bot_y is None:
            continue
        bh = bot_y - top_y + 1
        if bh < max(10, int(0.6 * hw_est)):
            continue
        # 衣物主导色：上衣（顶段 2%-48%）/ 下装（60%-98%）
        def _dom_color(y0, y1):
            y0 = max(0, min(H, y0)); y1 = max(y0 + 1, min(H, y1))
            cc = color_idx[y0:y1, col_lo:col_hi]
            cc = cc[cc >= 0]
            if cc.size < max(6, 0.12 * (y1 - y0) * (col_hi - col_lo)):
                return None, 0.0, cc.size
            cnt = np.bincount(cc, minlength=len(PALETTE))
            kk = int(np.argmax(cnt))
            return kk, float(cnt[kk] / cc.size), int(cc.size)

        uy0 = top_y + int(0.02 * bh)
        uy1 = top_y + max(int(0.48 * bh), int(0.02 * bh) + 1)
        ly0 = top_y + int(0.60 * bh)
        ly1 = top_y + max(int(0.98 * bh), int(0.60 * bh) + 1)
        u_k, u_frac, u_n = _dom_color(uy0, uy1)
        l_k, l_frac, l_n = _dom_color(ly0, ly1)
        if u_k is None or l_k is None or u_frac < 0.50 or l_frac < 0.50:
            continue
        if u_k == l_k:
            continue
        # 取与目标颜色一致的实际像素确定身体列范围（避免把旁边同色物算进 bbox）
        body_mask = np.zeros((H, W), dtype=bool)
        sel = color_idx[top_y:bot_y + 1, col_lo:col_hi]
        body_mask[top_y:bot_y + 1, col_lo:col_hi] = (sel == u_k) | (sel == l_k)
        ys_b, xs_b = np.where(body_mask)
        if xs_b.size == 0:
            continue
        c0, c1 = int(xs_b.min()), int(xs_b.max()) + 1
        y_top_all = int(max(0, np.floor(top_y - 0.25 * bh)))
        y_bot_all = bot_y + 1
        if y_bot_all - horizon <= 1.5:
            continue
        d = float(f * cam_h / (y_bot_all - horizon - 0.5))
        if not (0.35 <= d <= 12.0):
            continue
        bearing = float(np.arctan((0.5 * (c0 + c1 - 1) - cx_img) / f))
        # 朝向/正侧面：在**由衣物框推出的头部区域**里统计肤色/头发像素
        ht0 = int(max(0, np.floor(top_y - 0.25 * bh)))
        ht1 = int(max(ht0 + 1, np.ceil(top_y - 0.065 * bh)))   # 排除颈部肤色带
        hc_mid = 0.5 * (c0 + c1 - 1)
        hc_half = max(2.0, 0.22 * (c1 - c0))
        hx0 = int(max(0, np.floor(hc_mid - hc_half)))
        hx1 = int(min(W, np.ceil(hc_mid + hc_half) + 1))
        h_skin_roi = skin[ht0:ht1, hx0:hx1]
        h_hair_roi = hair[ht0:ht1, hx0:hx1]
        h_skin = int(h_skin_roi.sum())
        h_hair = int(h_hair_roi.sum())
        head_total = h_skin + h_hair
        front_score = float(h_skin / max(head_total, 1))
        side_sign = 0.0
        asym = 0.0
        if h_skin > 0:
            mid_col = 0.5 * (hx0 + hx1 - 1)
            ys_s, xs_s = np.where(h_skin_roi)
            left = int((hx0 + xs_s < mid_col).sum())
            right = int((hx0 + xs_s >= mid_col).sum())
            asym = float((right - left) / max(right + left, 1))
            if abs(asym) > 0.50:
                side_sign = float(np.sign(asym))
        if head_total == 0 or front_score <= 0.12:
            front = "back"
        elif front_score >= 0.48:
            front = "front" if abs(asym) <= 0.50 else "side"
        else:
            front = "side"
        head_clipped = bool(ht0 <= 0)
        h_est = float((y_bot_all - y_top_all) * d / f) if not head_clipped else 1.70
        h_est = float(np.clip(h_est, 1.40, 1.95))
        dets.append(VlogDetection(
            bbox=(int(c0), int(y_top_all), int(c1), int(y_bot_all)),
            bearing=bearing, dist=d,
            upper=PALETTE[u_k], lower=PALETTE[l_k],
            front=front, front_score=front_score,
            head_clipped=head_clipped, height_est=h_est,
            n_px=int(body_mask.sum()), side_sign=side_sign,
        ))
    # 近距（<2.4 m）头部已超出画面上沿：退化为「衣物身体块」检测（仅当常规检测为空）
    if not dets:
        lab_c, nc = ndi.label(cloth, structure=np.ones((3, 3), dtype=int))
        if nc > 0:
            objs_c = ndi.find_objects(lab_c)
            for kc, slc in enumerate(objs_c, start=1):
                if slc is None:
                    continue
                rr0, rr1 = slc[0].start, slc[0].stop
                cc0, cc1 = slc[1].start, slc[1].stop
                bh, bw = rr1 - rr0, cc1 - cc0
                if bh < 18 or bw < 8 or bh / max(bw, 1) < 1.15:
                    continue
                comp = (lab_c[rr0:rr1, cc0:cc1] == kc)
                if int(comp.sum()) < 80:
                    continue
                def _dom(y0f, y1f):
                    y0 = rr0 + int(y0f * bh)
                    y1 = rr0 + max(int(y1f * bh), int(y0f * bh) + 1)
                    c = color_idx[y0:y1, cc0:cc1]
                    c = c[c >= 0]
                    if c.size < 10:
                        return None, 0.0
                    cnt = np.bincount(c, minlength=len(PALETTE))
                    kk = int(np.argmax(cnt))
                    return kk, float(cnt[kk] / c.size)
                uk, uf = _dom(0.05, 0.40)
                lk, lf = _dom(0.55, 0.92)
                if uk is None or lk is None or uf < 0.5 or lf < 0.5 or uk == lk:
                    continue
                y_bot = rr1
                if y_bot - horizon <= 1.5:
                    continue
                d = float(f * cam_h / (y_bot - horizon - 0.5))
                if not (0.5 <= d <= 3.2):
                    continue
                c0, c1 = cc0, cc1
                bearing = float(np.arctan((0.5 * (c0 + c1 - 1) - cx_img) / f))
                dets.append(VlogDetection(
                    bbox=(int(c0), int(rr0), int(c1), int(rr1)),
                    bearing=bearing, dist=d,
                    upper=PALETTE[uk], lower=PALETTE[lk],
                    front="side", front_score=0.0,
                    head_clipped=True, height_est=1.72,
                    n_px=int(comp.sum()), side_sign=0.0))
    # 同一人可能因头部发/脸被分成多个头连通域（或胡须/碎片）→ 合并重叠检测
    dets.sort(key=lambda d: -d.n_px)
    merged = []
    for d in dets:
        dup = False
        c0, r0, c1, r1 = d.bbox
        for m in merged:
            mc0, mr0, mc1, mr1 = m.bbox
            x_ov = min(c1, mc1) - max(c0, mc0)
            y_ov = min(r1, mr1) - max(r0, mr0)
            same_bottom = abs(r1 - mr1) <= max(5, 0.15 * min(r1 - r0, mr1 - mr0))
            if x_ov > 0.10 * min(c1 - c0, mc1 - mc0) and \
                    y_ov > 0.25 * min(r1 - r0, mr1 - mr0) and \
                    same_bottom and abs(d.dist - m.dist) < 0.6:
                dup = True
                break
        if not dup:
            merged.append(d)
    merged.sort(key=lambda d: -d.n_px)
    return merged


def dets_to_world(dets, pose_xy, pose_theta):
    """由机器人位姿把检测的 (bearing, dist) 转为世界坐标，写入 `ctrl_xy`。"""
    px, py = float(pose_xy[0]), float(pose_xy[1])
    th = float(pose_theta)
    for d in dets:
        a = th + float(d.bearing)
        d.ctrl_xy = np.array([px + d.dist * np.cos(a), py + d.dist * np.sin(a)],
                             dtype=np.float64)
    return dets


def _app_match(det, want):
    if not want:
        return 0.0
    s = 0.0
    if det.upper == want.get("upper"):
        s += 0.5
    if det.lower == want.get("lower"):
        s += 0.5
    return s


@dataclass
class _Track:
    tid: int
    xy: np.ndarray
    vel: np.ndarray
    upper: str
    lower: str
    front: str = "side"
    last_seen: float = 0.0
    hits: int = 0
    misses: int = 0
    height: float = 1.70
    det: VlogDetection = None
    conf: float = 1.0
    prev_det_xy: np.ndarray = None
    prev_det_t: float = -1e9
    hist: list = field(default_factory=list)
    bbox: tuple = None          # 上一帧图像包围盒（SORT/ByteTrack 式关联用）
    kf: object = None           # 卡尔曼滤波器（kf_mem / sort / bytetrack 臂用）


class VlogTargetTracker:
    """目标选人 + 外观/时空记忆重识别（D2）。

    参数开关用于逐项消融：
      use_appearance : 是否用外观（上衣/下装颜色）做匹配/保持
      use_memory     : 是否用世界坐标记忆（丢检后按预测位置重捕获）
      use_motion     : 是否做常速度外推
      use_hysteresis : 是否延迟切换（防误切到同色干扰）
    """

    def __init__(self, instruction: str = "", dt: float = 0.1,
                 use_appearance: bool = True, use_memory: bool = True,
                 use_motion: bool = True, use_hysteresis: bool = True,
                 lost_switch_s: float = 2.0, gate_m: float = 1.35,
                 selection_mode: str = "full"):
        self.want = parse_instruction(instruction)
        self.dt = float(dt)
        self.use_appearance = bool(use_appearance)
        self.use_memory = bool(use_memory)
        self.use_motion = bool(use_motion)
        self.use_hysteresis = bool(use_hysteresis)
        self.lost_switch_s = float(lost_switch_s)
        self.gate_m = float(gate_m)
        self.selection_mode = selection_mode   # full / color_only / nearest
        self.tracks: dict[int, _Track] = {}
        self._next_id = 1
        self.target_id = None
        self.t = 0.0
        self.last_seen_t = -1e9
        self.first_selection_correct = None  # 由环境/脚本按真值评估
        self.switch_count = 0
        self.wrong_lock_by_self = 0
        self.last_sel = None

    def reset(self, instruction: str = ""):
        if instruction:
            self.want = parse_instruction(instruction)
        self.tracks.clear()
        self._next_id = 1
        self.target_id = None
        self.t = 0.0
        self.last_seen_t = -1e9
        self.switch_count = 0
        self.last_sel = None

    # ------------------------------------------------------------ 更新
    def _predict_track(self, tr):
        """一帧预测（默认：常速度外推；`kf_mem` 臂会换成卡尔曼预测）。"""
        tr.misses += 1
        if self.use_motion:
            tr.xy = tr.xy + tr.vel * self.dt

    def _absorb_detection(self, tr, d):
        """把一帧检测并入轨迹状态（默认：世界坐标指数平滑记忆槽）。

        `kf_mem` 臂覆盖为「卡尔曼更新」，`bev_mem` 臂在平滑之外再累积证据图。
        """
        if self.use_memory:
            tr.xy = 0.88 * tr.xy + 0.12 * d.ctrl_xy
        else:
            tr.xy = d.ctrl_xy.copy()
            tr.vel = np.zeros(2)

    def _selection_bonus(self, tr, pose_xy):
        """选人打分附加项（默认 0；`bev_mem` 臂用证据图方向做偏置）。"""
        return 0.0

    def _ok(self, tr):
        """候选准入：默认要求上/下装与指令同时匹配（`nearest`/`color_only` 例外）。"""
        if self.selection_mode == "nearest":
            return True
        if self.selection_mode == "color_only" or not self.use_appearance:
            return True
        if not self.want:
            return True
        return (tr.upper == self.want.get("upper") and
                tr.lower == self.want.get("lower"))

    def _candidates(self, pose_xy):
        """候选打分（默认：外观匹配 3.0 + 距离 0.25 + 记忆连续性 0.5）。"""
        p0 = np.asarray(pose_xy, float)
        candidates = []
        for tid, tr in self.tracks.items():
            if not self._ok(tr):
                continue
            if tr.det is None:          # 只从「当前可见」的检测里选
                continue
            score = 0.0
            if self.use_appearance and self.want:
                score += 3.0 * _app_match(tr.det, self.want)
            if self.selection_mode == "nearest":
                score = -float(np.linalg.norm(tr.xy - p0))
            else:
                score -= 0.25 * float(np.linalg.norm(tr.xy - p0))
            score += self._selection_bonus(tr, pose_xy)
            if self.target_id in self.tracks:
                old = self.tracks[self.target_id]
                if self.use_memory:
                    score -= 0.5 * float(np.linalg.norm(tr.xy - old.xy))
            candidates.append((score, tid))
        candidates.sort(reverse=True)
        return candidates

    def update(self, dets, pose_xy, pose_theta, dt=None):
        self.t += float(self.dt if dt is None else dt)
        dets = list(dets)
        # 1) 用位姿换算世界坐标
        for d in dets:
            if d.ctrl_xy is None:
                d.ctrl_xy = np.array([
                    pose_xy[0] + d.dist * np.cos(pose_theta + d.bearing),
                    pose_xy[1] + d.dist * np.sin(pose_theta + d.bearing)], dtype=float)

        # 2) 跟踪预测
        alive = {}
        for tid, tr in self.tracks.items():
            self._predict_track(tr)
            alive[tid] = tr

        # 3) 贪心关联：代价 = 距离(有记忆时) - 外观匹配奖励
        pairs = []
        for i, d in enumerate(dets):
            for tid, tr in alive.items():
                cost = float(np.linalg.norm(d.ctrl_xy - tr.xy)) if self.use_memory else 0.0
                if self.use_memory and cost > self.gate_m:
                    continue
                if self.use_appearance:
                    am = _app_match(d, {"upper": tr.upper, "lower": tr.lower})
                    cost += (0.5 - am) * 1.6
                    if am < 0.5 and not self.use_memory:
                        continue
                pairs.append((cost, i, tid))
        pairs.sort(key=lambda x: x[0])
        used_d, used_t = set(), set()
        matched = {}
        for cost, i, tid in pairs:
            if i in used_d or tid in used_t:
                continue
            used_d.add(i); used_t.add(tid)
            d = dets[i]
            tr = alive[tid]
            prev_xy = tr.xy.copy()
            if self.use_motion:
                # 强低通后的世界坐标存历史；在 2 s 窗口上做线性回归估速（抑制测距量化）
                tr.hist.append((self.t, tr.xy.copy()))
                tr.hist = [(tt, pp) for tt, pp in tr.hist
                           if self.t - tt <= 2.4]
                if len(tr.hist) >= 6:
                    ts = np.array([h[0] for h in tr.hist])
                    ps = np.array([h[1] for h in tr.hist])
                    if float(ts[-1] - ts[0]) >= 0.7:
                        tc = ts - ts.mean()
                        den = float(np.dot(tc, tc))
                        if den > 1e-6:
                            slope = (tc[:, None] * (ps - ps.mean(axis=0))).sum(axis=0) / den
                            if float(np.linalg.norm(slope)) < 0.055:
                                slope = np.zeros(2)
                            tr.vel = 0.75 * tr.vel + 0.25 * slope
            self._absorb_detection(tr, d)
            if self.use_appearance:
                tr.upper, tr.lower = d.upper, d.lower
            tr.front = d.front
            tr.height = d.height_est
            tr.last_seen = self.t
            tr.hits += 1
            tr.misses = 0
            tr.det = d
            d.track_id = tid
            matched[i] = tid
        # 4) 未匹配检测 → 新 track
        for i, d in enumerate(dets):
            if i in matched:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = _Track(tid=tid, xy=d.ctrl_xy.copy(), vel=np.zeros(2),
                        upper=d.upper, lower=d.lower, front=d.front,
                        last_seen=self.t, hits=1, det=d)
            tr.height = d.height_est
            alive[tid] = tr
            d.track_id = tid
        # 清理长时间未见的 track（保留较久历史用于记忆重连）
        self.tracks = {tid: tr for tid, tr in alive.items()
                       if (self.t - tr.last_seen) <= 30.0}

        # 5) 目标选择 / 保持 / 切换
        # 消融臂：nearest（忽略指令只选最近） / color_only（单帧仅上衣颜色匹配）
        if self.selection_mode in ("nearest", "color_only"):
            best_tid, best_score = None, 1e9
            for tid, tr in self.tracks.items():
                if tr.det is None or tr.misses != 0:
                    continue
                if self.selection_mode == "color_only":
                    if not self.want or tr.det.upper != self.want.get("upper"):
                        continue
                d_rob = float(np.linalg.norm(tr.xy - np.asarray(pose_xy, float)))
                if d_rob < best_score:
                    best_score, best_tid = d_rob, tid
            if best_tid is not None:
                if self.target_id is not None and best_tid != self.target_id:
                    self.switch_count += 1
                self.target_id = best_tid
                self.last_sel = self.tracks[best_tid]
                self.last_seen_t = self.t
            return self.selected()

        candidates = self._candidates(pose_xy)

        # 当前目标仍可见且匹配 → 保持（迟滞）
        cur = self.tracks.get(self.target_id) if self.target_id is not None else None
        cur_visible = cur is not None and cur.det is not None and cur.misses == 0
        cur_ok = cur is not None and (not self.want or not self.use_appearance or
                                      (cur.upper == self.want.get("upper") and
                                       cur.lower == self.want.get("lower")))
        lost_for = self.t - self.last_seen_t
        if cur_visible and cur_ok:
            self.last_seen_t = self.t
        elif cur is not None and self.use_memory and lost_for < self.lost_switch_s \
                and self.use_hysteresis:
            # 丢失未超过容忍窗：优先按记忆保持旧目标（不切到旁边同色人）
            pass
        else:
            # 需要重新选人
            if candidates:
                best_tid = candidates[0][1]
                if self.target_id is None:
                    self.target_id = best_tid
                elif best_tid != self.target_id:
                    if not self.use_hysteresis or lost_for >= self.lost_switch_s or cur is None:
                        self.target_id = best_tid
                        self.switch_count += 1
        if self.target_id is not None and self.target_id in self.tracks:
            sel = self.tracks[self.target_id]
            self.last_sel = sel
            if sel.det is not None and sel.misses == 0:
                self.last_seen_t = self.t
        # 当前目标丢失超过容忍窗且没有候选 → 返回预测/记忆位置（无 det）
        return self.selected()

    def selected(self):
        """返回当前选中目标的观测/记忆状态（dict）或 None。"""
        tr = self.tracks.get(self.target_id) if self.target_id is not None else None
        if tr is None:
            return None
        out = {
            "track_id": tr.tid,
            "xy": tr.xy.copy(),
            "vel": tr.vel.copy(),
            "upper": tr.upper, "lower": tr.lower,
            "height": tr.height,
            "front": tr.front,
            "seen": bool(tr.det is not None and tr.misses == 0),
            "det": tr.det if (tr.det is not None and tr.misses == 0) else None,
            "lost_for": float(self.t - tr.last_seen),
            "hits": tr.hits,
        }
        return out

    def choose_visible_det(self):
        """当前选中目标若在本帧可见则返回其检测，否则 None。"""
        tr = self.tracks.get(self.target_id) if self.target_id is not None else None
        if tr is not None and tr.det is not None and tr.misses == 0:
            return tr.det
        return None


# ================================================================ 外部方法对比臂
# 以下四个类只用于**对比实验**，不参与主方法（vlog_full）的任何路径。
# 统一披露：这是「同类机制的可比实现」，不是原论文的逐行复刻——
# 关联用图像包围盒 IoU、状态用匀速卡尔曼、置信度用检测像素数代理，
# 三处简化都写在各类的 docstring 里，论文表格须标注为「…式」。

def _bbox_iou(a, b):
    """两个 `(c0, r0, c1, r1)` 半开区间的交并比。"""
    if a is None or b is None:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = float(iw * ih)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-9)


class _KalmanXY:
    """4 维匀速卡尔曼（位置 + 速度），纯 numpy 实现。

    选它的理由：SORT/ByteTrack 的预测步都是匀速模型；不引 `filterpy`
    这类额外依赖，便于在任何机器上复现。
    """

    def __init__(self, xy, dt, q=0.02, r=0.08):
        self.dt = float(dt)
        self.x = np.array([float(xy[0]), float(xy[1]), 0.0, 0.0], float)
        self.P = np.eye(4) * 0.5
        self.q, self.r = float(q), float(r)

    def predict(self):
        dt = self.dt
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt],
                      [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.eye(4) * self.q
        return self.x[:2].copy()

    def update(self, z):
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        y = np.asarray(z, float) - H @ self.x
        S = H @ self.P @ H.T + np.eye(2) * self.r
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        return self.x[:2].copy(), self.x[2:4].copy()


class _EvidenceGrid:
    """12 方位 × 4 距离的证据网格（与 `perception.PolarBEV` 同构，按 Vlog 属性匹配）。

    与主方法记忆槽的区别：不存单点世界坐标，而存**带衰减的方向证据分布**，
    重捕获时用「证据峰方向」给候选打分，而不是用单一预测点。
    """

    N_A, N_R = 12, 4

    def __init__(self, decay=0.97, max_range=7.0):
        self.decay = float(decay)
        self.max_range = float(max_range)
        self.g = np.zeros((self.N_R, self.N_A), float)

    def step(self):
        self.g *= self.decay

    def add(self, bearing_world, dist, s=0.6):
        ai = int(round((float(bearing_world) + np.pi) / (2 * np.pi) * self.N_A)) % self.N_A
        ri = int(min(self.N_R - 1, max(0, round(float(dist) / self.max_range * self.N_R))))
        self.g[ri, ai] = min(1.0, self.g[ri, ai] + s)

    def peak_bearing(self):
        if float(self.g.max()) < 0.15:
            return None
        ri, ai = np.unravel_index(int(np.argmax(self.g)), self.g.shape)
        return float((ai + 0.5) / self.N_A * 2 * np.pi - np.pi)


class KfMemTracker(VlogTargetTracker):
    """**卡尔曼记忆**对比臂：把「世界坐标指数平滑槽」换成匀速卡尔曼滤波。

    其余部分（外观匹配、迟滞、切换逻辑）与主方法完全相同，唯一差别是
    记忆状态的估计方式——用来回答「记忆的增益是不是只来自平滑」。
    """

    def __init__(self, **kw):
        kw.setdefault("use_memory", True)
        kw.setdefault("use_motion", True)
        super().__init__(**kw)

    def _predict_track(self, tr):
        tr.misses += 1
        if tr.kf is None:
            return
        tr.xy = tr.kf.predict()
        tr.vel = tr.kf.x[2:4].copy()

    def _absorb_detection(self, tr, d):
        if tr.kf is None:
            tr.kf = _KalmanXY(d.ctrl_xy, self.dt)
            tr.xy = d.ctrl_xy.copy()
            tr.vel = np.zeros(2)
            return
        tr.xy, tr.vel = tr.kf.update(d.ctrl_xy)


class HybridMemTracker(VlogTargetTracker):
    """**E27 组合臂**：选人（谁）用 `vlog_full` 的路径，状态（在哪/多快）用卡尔曼。

    由 E25 的互补结论派生：occl 下 full 认对率 0.710 但认对时 FrontTCR 只有 0.080
    （平滑记忆跟随慢），kf_mem 认对率 0.295 但认对时 0.303（卡尔曼状态更跟手）。
    本臂把两件事分工：
      · 选人 / 关联门限 / 候选打分 / 迟滞切换 → 一律沿用 `vlog_full`（`tr.xy`）；
      · 对外输出的 `xy`/`vel`（策略的朝向估计、重捕获目标、上报位置）→ 卡尔曼状态。
    这样不改主方法的任何判定，只多维护一路与 `kf_mem` 同参的卡尔曼状态。
    """

    def __init__(self, **kw):
        kw.setdefault("use_memory", True)
        kw.setdefault("use_motion", True)
        super().__init__(**kw)

    def _predict_track(self, tr):
        super()._predict_track(tr)        # full：常速度外推（保持选人路径不变）
        if tr.kf is not None:
            tr.kf.predict()               # 并行卡尔曼：预测步

    def _absorb_detection(self, tr, d):
        super()._absorb_detection(tr, d)  # full：世界坐标指数平滑（供选人）
        if tr.kf is None:                 # 并行卡尔曼：观测更新步
            tr.kf = _KalmanXY(d.ctrl_xy, self.dt)
        else:
            tr.kf.update(d.ctrl_xy)

    def selected(self):
        out = super().selected()
        if out is None:
            return out
        tr = self.tracks.get(self.target_id) if self.target_id is not None else None
        if tr is not None and tr.kf is not None:
            out["xy"] = tr.kf.x[:2].copy()
            out["vel"] = tr.kf.x[2:4].copy()
        return out


class GatedMemTracker(VlogTargetTracker):
    """**E28 遮挡门控组合臂**：只在「连续丢检达到门限」时输出卡尔曼状态。

    由 E27 的机制诊断派生：`HybridMemTracker` 无条件把卡尔曼状态交给策略——
    遮挡（occl）下更跟手，但人群（crowd）下卡尔曼速度噪声干扰朝向估计、
    拐弯/停步后匀速外推漂移，FrontTCR 从 0.338 掉到 0.162。
    本臂只改一件事：切换信号只用**因果可观测**的连续丢检时长
    `lost_for = 当前时刻 − 目标最后被检出时刻`（不读场景标签/真值）：

      · `lost_for < τ`（目标可见或刚丢失）→ 输出与 `vlog_full` 完全一致的状态
        （世界坐标指数平滑位置 + 2.4 s 回归速度，朝向估计稳定）；
      · `lost_for ≥ τ`（判定为遮挡态）→ 输出与 `kf_mem` 同参的卡尔曼预测状态。

    关联、选人、迟滞与 `vlog_full` 完全相同；KF 仅在内部并行维护，不参与选人。
    τ 预登记主门限 0.4 s（E28，`exp_plan.yaml`）。
    """

    def __init__(self, gate_lost_s=0.40, **kw):
        kw.setdefault("use_memory", True)
        kw.setdefault("use_motion", True)
        super().__init__(**kw)
        self.gate_lost_s = float(gate_lost_s)

    def _predict_track(self, tr):
        super()._predict_track(tr)        # full：常速度外推（保持选人路径不变）
        if tr.kf is not None:
            tr.kf.predict()               # 并行卡尔曼：预测步

    def _absorb_detection(self, tr, d):
        super()._absorb_detection(tr, d)  # full：世界坐标指数平滑（供选人）
        if tr.kf is None:                 # 并行卡尔曼：观测更新步
            tr.kf = _KalmanXY(d.ctrl_xy, self.dt)
        else:
            tr.kf.update(d.ctrl_xy)

    def selected(self):
        out = super().selected()
        if out is None:
            return out
        tr = self.tracks.get(self.target_id) if self.target_id is not None else None
        if (tr is not None and tr.kf is not None
                and float(out["lost_for"]) >= self.gate_lost_s):
            out["xy"] = tr.kf.x[:2].copy()
            out["vel"] = tr.kf.x[2:4].copy()
        return out


class KfPosTracker(VlogTargetTracker):
    """**探索臂（E29 候选）**：只替换位置通道，速度通道仍用 full 的回归速度。

    由 E28 pilot 的机制诊断派生：`HybridMemTracker` 在人群下的退化来自
    `out["vel"] = kf.x[2:4]`——卡尔曼速度噪声在目标慢速/停步时越过 0.05 m/s
    门限并把朝向估反（seed 7057 的 k=7 处 heading 误差 −174° → 误判人前位置）；
    而遮挡下的增益可能来自卡尔曼位置在丢检间隔后的外推。
    本臂把两个通道解耦：`xy` 用与 `kf_mem` 同参的卡尔曼状态，`vel` 保持
    `vlog_full` 的 2.4 s 回归速度（含 0.055 m/s 死区），从而不改朝向通道。
    """

    def __init__(self, **kw):
        kw.setdefault("use_memory", True)
        kw.setdefault("use_motion", True)
        super().__init__(**kw)

    def _predict_track(self, tr):
        super()._predict_track(tr)
        if tr.kf is not None:
            tr.kf.predict()

    def _absorb_detection(self, tr, d):
        super()._absorb_detection(tr, d)
        if tr.kf is None:
            tr.kf = _KalmanXY(d.ctrl_xy, self.dt)
        else:
            tr.kf.update(d.ctrl_xy)

    def selected(self):
        out = super().selected()
        if out is None:
            return out
        tr = self.tracks.get(self.target_id) if self.target_id is not None else None
        if tr is not None and tr.kf is not None:
            out["xy"] = tr.kf.x[:2].copy()
        return out


class VisGatedTracker(VlogTargetTracker):
    """**探索臂（E29 候选）**：滑窗可见率门控「遮挡态」，遮挡态才切卡尔曼状态。

    机制依据（E28 pilot 轨迹诊断）：
      · occl 下卡尔曼速度让朝向估计在遮挡间隔后仍保持正确（full 的 2.4 s 回归
        速度在频繁丢检时被 0.055 m/s 死区归零/滞后）→ 遮挡场景需要卡尔曼状态；
      · crowd 下目标可见率高、运动平稳，卡尔曼速度噪声会在慢速时把朝向估反
        （seed 7057 k=7：heading 误差异常 −174°）→ 跟踪稳定时应用 full 回归速度。
    门控信号只用**因果可观测**的历史检出率（不读场景标签/真值）：
      ρ_t = 最近 W 帧中选中目标被检出的帧比例（W=25，2.5 s）。
      状态机带迟滞：ρ < lo（0.35）进入遮挡态；ρ > hi（0.55）退出。
      遮挡态 → 输出与 `kf_mem` 同参的卡尔曼 xy/vel；否则 → 与 `vlog_full` 完全一致。
    选人/关联/迟滞始终走 `vlog_full` 路径，KF 仅内部并行维护。
    """

    def __init__(self, win=25, lo=0.35, hi=0.55, **kw):
        kw.setdefault("use_memory", True)
        kw.setdefault("use_motion", True)
        super().__init__(**kw)
        self.vis_win = int(win)
        self.vis_lo = float(lo)
        self.vis_hi = float(hi)
        self._vis_hist = deque(maxlen=self.vis_win)
        self._occl_mode = False

    def reset(self, instruction: str = ""):
        super().reset(instruction)
        self._vis_hist.clear()
        self._occl_mode = False

    def _predict_track(self, tr):
        super()._predict_track(tr)
        if tr.kf is not None:
            tr.kf.predict()

    def _absorb_detection(self, tr, d):
        super()._absorb_detection(tr, d)
        if tr.kf is None:
            tr.kf = _KalmanXY(d.ctrl_xy, self.dt)
        else:
            tr.kf.update(d.ctrl_xy)

    def update(self, dets, pose_xy, pose_theta, dt=None):
        out = super().update(dets, pose_xy, pose_theta, dt)
        seen = bool(out is not None and out.get("seen", False))
        self._vis_hist.append(1.0 if seen else 0.0)
        if len(self._vis_hist) >= 5:
            rho = sum(self._vis_hist) / len(self._vis_hist)
            if (not self._occl_mode) and rho < self.vis_lo:
                self._occl_mode = True
            elif self._occl_mode and rho > self.vis_hi:
                self._occl_mode = False
        if out is not None and self._occl_mode:
            tr = self.tracks.get(self.target_id) if self.target_id is not None else None
            if tr is not None and tr.kf is not None:
                out["xy"] = tr.kf.x[:2].copy()
                out["vel"] = tr.kf.x[2:4].copy()
        return out


class BevMemTracker(VlogTargetTracker):
    """**BEV 证据图记忆**对比臂：记忆用方向证据分布，选人时按证据峰方向偏置。

    与 `KfMemTracker` 的区别：卡尔曼给「一个点」，证据图给「一个分布」；
    用来检验「分布比单点更能告诉模型何时该信记忆」这一假设（对应 E15）。
    """

    def __init__(self, **kw):
        kw.setdefault("use_memory", True)
        super().__init__(**kw)
        self.bev = _EvidenceGrid()
        self._theta = 0.0

    def update(self, dets, pose_xy, pose_theta, dt=None):
        self._theta = float(pose_theta)
        self.bev.step()
        return super().update(dets, pose_xy, pose_theta, dt)

    def _absorb_detection(self, tr, d):
        super()._absorb_detection(tr, d)
        if self.want and _app_match(d, self.want) >= 0.5:
            self.bev.add(self._theta + float(d.bearing), float(d.dist))

    def _ok(self, tr):
        """准入放宽到「上装或下装任一匹配」——同色干扰也会进入候选，
        由证据图方向去分辨（这正是 BEV 记忆要承担的判别职责）。"""
        if not self.want:
            return True
        hit = 0
        if tr.upper == self.want.get("upper"):
            hit += 1
        if tr.lower == self.want.get("lower"):
            hit += 1
        return hit >= 1

    def _candidates(self, pose_xy):
        p0 = np.asarray(pose_xy, float)
        out = []
        for tid, tr in self.tracks.items():
            if tr.det is None or not self._ok(tr):
                continue
            app = _app_match(tr.det, self.want) if self.want else 1.0
            if app < 0.5:
                continue
            score = 2.0 * app - 0.25 * float(np.linalg.norm(tr.xy - p0))
            score += self._selection_bonus(tr, pose_xy)
            if self.target_id in self.tracks:
                score -= 0.5 * float(np.linalg.norm(
                    tr.xy - self.tracks[self.target_id].xy))
            out.append((score, tid))
        out.sort(reverse=True)
        return out

    def _selection_bonus(self, tr, pose_xy):
        peak = self.bev.peak_bearing()
        if peak is None or tr.det is None:
            return 0.0
        v = np.asarray(tr.xy, float) - np.asarray(pose_xy, float)
        a = float(np.arctan2(v[1], v[0]))
        diff = abs((a - peak + np.pi) % (2 * np.pi) - np.pi)
        return -1.2 * diff / np.pi


class ExternalStyleTracker(VlogTargetTracker):
    """**SORT 式 / ByteTrack 式**外部跟踪器对比臂。

    - `style="sort"`：卡尔曼预测世界坐标，图像包围盒 **IoU + 匈牙利**关联；
      目标**只在首次锁定时用一次外观**，之后仅靠运动关联维持（经典跟踪器
      没有外观重识别，这正是它在本任务上的预期短板）。
    - `style="bytetrack"`：同样的关联，但**分两阶段**——先关联高置信检测，
      再用剩余轨迹关联低置信检测（原方法用检测分数，这里用检测像素数
      `n_px` 作为置信度代理，属简化）。

    ⚠️ 简化披露：预测框直接沿用上一帧检测框（未做图像域卡尔曼），
    因此 IoU 门限比原论文宽松；门槛值 `iou_gate` 在 `__init__` 里可调。
    """

    def __init__(self, style="sort", iou_gate=0.10, rebind_after=3.0, **kw):
        kw.setdefault("use_memory", True)
        kw.setdefault("use_appearance", True)
        kw["selection_mode"] = style
        super().__init__(**kw)
        self.style = str(style)
        self.iou_gate = float(iou_gate)
        self.rebind_after = float(rebind_after)

    def update(self, dets, pose_xy, pose_theta, dt=None):
        from scipy.optimize import linear_sum_assignment

        self.t += float(self.dt if dt is None else dt)
        dets = list(dets)
        for d in dets:
            if d.ctrl_xy is None:
                d.ctrl_xy = np.array([
                    pose_xy[0] + d.dist * np.cos(pose_theta + d.bearing),
                    pose_xy[1] + d.dist * np.sin(pose_theta + d.bearing)], dtype=float)

        # 1) 预测
        alive = {}
        for tid, tr in self.tracks.items():
            tr.misses += 1
            if tr.kf is not None:
                tr.xy = tr.kf.predict()
                tr.vel = tr.kf.x[2:4].copy()
            else:
                tr.xy = tr.xy + tr.vel * self.dt
            alive[tid] = tr
        tids = list(alive)

        # 2) IoU 关联（可两阶段）
        iou = np.zeros((len(dets), len(tids)), float)
        for i, d in enumerate(dets):
            for j, tid in enumerate(tids):
                iou[i, j] = _bbox_iou(d.bbox, alive[tid].bbox)

        matched, used_d, used_t = {}, set(), set()

        def _assoc(rows, cols):
            if not rows or not cols:
                return
            sub = iou[np.ix_(rows, cols)]
            r, c = linear_sum_assignment(-sub)
            for a, b in zip(r, c):
                if sub[a, b] < self.iou_gate:
                    continue
                i, j = rows[a], cols[b]
                matched[i] = tids[j]
                used_d.add(i)
                used_t.add(j)

        if self.style == "bytetrack" and dets:
            conf = np.array([float(getattr(d, "n_px", 0)) for d in dets])
            thr = float(np.median(conf))
            high = [i for i, c in enumerate(conf) if c >= thr]
            low = [i for i, c in enumerate(conf) if c < thr]
            _assoc(high, list(range(len(tids))))
            _assoc(low, [j for j in range(len(tids)) if j not in used_t])
        else:
            _assoc(list(range(len(dets))), list(range(len(tids))))

        # 3) 应用匹配
        for i, tid in matched.items():
            d, tr = dets[i], alive[tid]
            if tr.kf is None:
                tr.kf = _KalmanXY(d.ctrl_xy, self.dt)
                tr.xy = d.ctrl_xy.copy()
            else:
                tr.xy, tr.vel = tr.kf.update(d.ctrl_xy)
            tr.upper, tr.lower = d.upper, d.lower
            tr.front = d.front
            tr.height = d.height_est
            tr.last_seen = self.t
            tr.hits += 1
            tr.misses = 0
            tr.det = d
            tr.bbox = d.bbox
            d.track_id = tid

        # 4) 未匹配 → 新轨迹
        for i, d in enumerate(dets):
            if i in used_d:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = _Track(tid=tid, xy=d.ctrl_xy.copy(), vel=np.zeros(2),
                        upper=d.upper, lower=d.lower, front=d.front,
                        last_seen=self.t, hits=1, det=d, bbox=d.bbox)
            tr.height = d.height_est
            alive[tid] = tr
            d.track_id = tid
        self.tracks = {tid: tr for tid, tr in alive.items()
                       if (self.t - tr.last_seen) <= 30.0}

        # 5) 选人：首次按外观绑定，其后只靠运动关联维持（SORT 式的核心限制）
        cur = self.tracks.get(self.target_id) if self.target_id is not None else None
        lost_for = self.t - self.last_seen_t
        if cur is None or lost_for >= self.rebind_after:
            best, best_score = None, -1e9
            for tid, tr in self.tracks.items():
                if tr.det is None or tr.misses != 0:
                    continue
                sc = 3.0 * _app_match(tr.det, self.want) if self.want else 1.0
                sc -= 0.25 * float(np.linalg.norm(tr.xy - np.asarray(pose_xy, float)))
                if sc > best_score:
                    best_score, best = sc, tid
            if best is not None and best != self.target_id:
                if self.target_id is not None:
                    self.switch_count += 1
                self.target_id = best
        if self.target_id is not None and self.target_id in self.tracks:
            sel = self.tracks[self.target_id]
            self.last_sel = sel
            if sel.det is not None and sel.misses == 0:
                self.last_seen_t = self.t
        return self.selected()


def make_target_tracker(mode="full", **kw):
    """按 `selection_mode` 造跟踪器：主方法走基类，对比臂走各自实现。"""
    if mode == "sort":
        return ExternalStyleTracker(style="sort", **kw)
    if mode == "bytetrack":
        return ExternalStyleTracker(style="bytetrack", **kw)
    if mode == "kf_mem":
        return KfMemTracker(**kw)
    if mode == "hybrid":
        return HybridMemTracker(**kw)
    if mode == "gated":
        return GatedMemTracker(**kw)
    if mode == "kf_pos":
        return KfPosTracker(**kw)
    if mode == "vgate":
        return VisGatedTracker(**kw)
    if mode == "bev_mem":
        return BevMemTracker(**kw)
    return VlogTargetTracker(selection_mode=mode, **kw)


def selftest(verbose: bool = True):
    """感知自测：指令解析、调色板色相、合成渲染检测与朝向判别。"""
    # 指令解析
    for app in ({"upper": "blue", "lower": "yellow"},
                {"upper": "red", "lower": "green"}):
        ins = generate_instruction(app)
        got = parse_instruction(ins)
        assert got == app, (ins, got, app)
    # 合成场景检测
    from .sensors import render
    from .env import calibrated_env
    from .world import segment_free

    class P:
        pass
    env = calibrated_env(seed=0)
    sc = env.scene
    base = sc.spawn
    chosen = None
    for k in range(72):
        a = k * np.pi / 36
        p = base + 3.0 * np.array([np.cos(a), np.sin(a)])
        if sc.is_free(p, margin=0.35) and segment_free(sc, base, p, 0.35):
            chosen = (a, p)
            break
    assert chosen is not None
    p = P()
    p.xy = chosen[1]
    p.radius = 0.25
    p.height = 1.70
    p.appearance = {"upper": "blue", "lower": "yellow"}
    pose = np.array([base[0], base[1], chosen[0]])
    ok = 0
    total = 0
    for heading_name, hval in (("front", chosen[0] + np.pi),
                               ("back", chosen[0])):
        p.heading = hval
        img = render(sc, pose, [p], width=160, height=120)
        dets = detect_persons(img, hfov_deg=CAMERA_HFOV_DEG, cam_h=CAMERA_HEIGHT)
        total += 1
        good = any(d.upper == "blue" and d.lower == "yellow" for d in dets)
        if good:
            ok += 1
        d0 = dets[0] if dets else None
        if verbose:
            print(f"[vlog_perception selftest] true={heading_name} dets={len(dets)} "
                  f"{None if d0 is None else (d0.upper, d0.lower, d0.front, round(d0.front_score,2), round(d0.dist,2))}")
    res = {"instruction_parse": 1.0, "detect_ok": ok, "detect_total": total}
    if verbose:
        print("[vlog_perception selftest]", res)
    return res


if __name__ == "__main__":
    selftest()
