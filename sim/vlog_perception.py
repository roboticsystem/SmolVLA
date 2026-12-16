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
            tr.misses += 1
            if self.use_motion:
                tr.xy = tr.xy + tr.vel * self.dt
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
            if self.use_memory:
                tr.xy = 0.88 * tr.xy + 0.12 * d.ctrl_xy
            else:
                tr.xy = d.ctrl_xy.copy()
                tr.vel = np.zeros(2)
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

        def _ok(tid, tr):
            if self.selection_mode == "nearest":
                return True
            if self.selection_mode == "color_only" or not self.use_appearance:
                if not self.want:
                    return True
                # 无外观记忆：只按当前检测是否匹配指令（后续由策略选最近）
                return tr.det is not None and (
                    tr.upper == self.want.get("upper") or
                    tr.lower == self.want.get("lower")) if False else True
            if not self.want:
                return True
            return (tr.upper == self.want.get("upper") and
                    tr.lower == self.want.get("lower"))

        candidates = []
        for tid, tr in self.tracks.items():
            if not _ok(tid, tr):
                continue
            # 选人优先看「当前可见且匹配」的检测
            if tr.det is None:
                continue
            score = 0.0
            if self.use_appearance and self.want:
                score += 3.0 * _app_match(tr.det, self.want)
            if self.selection_mode == "nearest":
                score = -float(np.linalg.norm(tr.xy - np.asarray(pose_xy, float)))
            else:
                score -= 0.25 * float(np.linalg.norm(tr.xy - np.asarray(pose_xy, float)))
            # 与既有目标连续性（记忆）奖励
            if self.target_id in self.tracks:
                old = self.tracks[self.target_id]
                if self.use_memory:
                    score -= 0.5 * float(np.linalg.norm(tr.xy - old.xy))
            candidates.append((score, tid))
        candidates.sort(reverse=True)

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
