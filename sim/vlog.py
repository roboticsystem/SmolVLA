"""E22–E24 · Vlog 正面跟拍 + 多人语义视觉选人 + 电子平视（单机零新增硬件）。

本模块是 E11 跟随任务的**拍摄形态扩展**（不改动 `sim/follow.py` 的既有路径）：

- **D1 正面 Vlog 跟拍**：机器人位于被跟随者**前方**、面向其脸部倒退跟拍；
  与 E11 的后随不同，目标转身/绕行后必须重新取位到「人前」。
- **D2 多人语义—视觉选人/ReID**：用属性指令（如「跟拍穿蓝色上衣、黄色裤子的人」）
  在多人中锁定目标；遮挡/丢失后沿用外观 + 世界坐标记忆 + 运动外推重捕获。
- **D3 低机位电子平视与构图纠正**：原始相机低位固定（仿真 cam_h=0.35 m，无云台），
  原始画面仰视且近距裁头；用纯旋转单应虚拟相机（`sim/vlog_view.py`）做俯仰/偏航/
  变焦补偿，并配合机器人距离/朝向闭环，使脸部落在目标构图区（上三分之一、居中）。

指标纪律
--------
- 环境真值仅用于 `metrics()` 与 `oracle` 上界臂；其余策略只消费
  `obs["image"] / obs["lidar"] / obs["state"] / obs["instruction"]`（无真值泄露）。
- 与 `exp_plan.yaml` E22–E24 登记口径一一对应；结果落 `export/`（gitignored）。
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from collections import deque

import numpy as np

from .env import CALIBRATED, ROBOT_RADIUS, _dilate, SemanticNavEnv
from .follow import (FollowEnv, FollowTarget, PERSON_H, PERSON_R,
                     ReactiveFollow, TARGET_SPEED, V_FRAC, OracleFollow,
                     steer_with_avoidance)
from .sensors import (CAMERA_HEIGHT, CAMERA_HFOV_DEG, LIDAR_MAX_RANGE,
                      lidar_scan, photometric_augment, render)
from .vlog_perception import (COLOR_CN, PALETTE, VlogDetection,
                              VlogTargetTracker, detect_persons,
                              dets_to_world, generate_instruction,
                              make_target_tracker, parse_instruction)
from .vlog_view import (camera_axes, intrinsics, pixel_to_dir,
                        project_dir, solve_view_for_target, view_errors,
                        virtual_view)
from .world import CELL, COLORS, is_free_dyn, occ_with_peds, segment_free

# ---------------------------------------------------------------- 常量
VLOG_SCENARIOS = ("front_walk", "front_turn", "vlog_crowd", "vlog_occl",
                  "vlog_narrow", "vlog_light")
VLOG_BAND = (2.85, 3.9)         # 正面拍摄距离带（留给虚拟平视足够的原始上方余量）
VLOG_WANT = 3.25                # 期望机位距离（带中心，保证头顶不裁且虚拟平视有效）
VLOG_VIEW_UV = (0.50, 0.38)     # 目标脸中心在输出画面的归一化位置（上三分之一居中）
VLOG_FRONT_TOL_DEG = 60.0       # 「正面」：目标朝向与目标→机器人方向夹角阈值
VLOG_TARGET_SPEED = 0.08        # 正面跟拍目标慢速行走（给 0.35 m/s 底盘留出绕到人前的取位时间）
VLOG_PALETTE = list(COLOR_CN.keys())

# 纯几何环路航点缓存（开阔空房各回合完全相同，避免每回合重复 BFS）
_VLOG_LOOP_CACHE = {}
# 带家具布局最长直通道缓存（公寓等户型固定，避免每回合重复扫描）
_VLOG_LINE_CACHE = {}
# 带家具布局演示时目标的行走速度（正式开阔房仍用 VLOG_TARGET_SPEED）
VLOG_LAYOUT_SPEED = 0.16


def _wrap(a):
    return (float(a) + np.pi) % (2 * np.pi) - np.pi


def _ang_diff(a, b):
    return abs(_wrap(float(a) - float(b)))


# ================================================================ Vlog 人物
class VlogPerson:
    """带朝向、外观与航点脚本的合成人物（目标/干扰共用；仅仿真任务层）。"""

    def __init__(self, xy, heading=0.0, appearance=None, height=PERSON_H,
                 speed=VLOG_TARGET_SPEED, radius=PERSON_R, waypoints=None,
                 loop=True, bounce=False, turn_rate=2.6, pid="p",
                 face_cb=None):
        self.xy = np.asarray(xy, dtype=np.float64)
        self.heading = float(heading)
        self.appearance = dict(appearance or {"upper": "blue", "lower": "yellow"})
        self.height = float(height)
        self.radius = float(radius)
        self.speed = float(speed)
        self.turn_rate = float(turn_rate)
        # face_cb：非 None 时每步把 heading 覆盖为「面向该点」——被跟拍对象
        # 边走边面向镜头。运动方向由航点 dirv 决定，与 heading 解耦，
        # 覆盖朝向不影响走位（渲染/感知正面判别读的是 heading）。
        self.face_cb = face_cb
        self._wps = [np.asarray(w, dtype=np.float64) for w in (waypoints or [])]
        self._wi = 0
        self._dir = 1
        self.loop = bool(loop)
        self.bounce = bool(bounce)
        self.wp = self._wps[0] if self._wps else self.xy.copy()
        self._pause_left = 0.0
        self._pause_at = None
        self._pause_sec = 0.0
        self.pid = pid
        self.end_turn = False
        self._at_end = False
        self._end_heading = None
        self.vel = np.zeros(2, dtype=np.float64)
        self.rgb = np.array(COLORS["red"], dtype=np.uint8)   # 仅供旧接口兼容

    def set_waypoints(self, wps, loop=None, bounce=None, start_idx=0):
        self._wps = [np.asarray(w, dtype=np.float64) for w in (wps or [])]
        self._wi = int(start_idx) % max(len(self._wps), 1)
        if loop is not None:
            self.loop = bool(loop)
        if bounce is not None:
            self.bounce = bool(bounce)
        if self._wps:
            self.wp = self._wps[self._wi].copy()

    def pause_at(self, xy, sec=1.5):
        self._pause_at = np.asarray(xy, dtype=np.float64)
        self._pause_sec = float(sec)
        self._pause_left = 0.0

    def _next_wp(self):
        if not self._wps:
            return self.xy.copy()
        if self.bounce:
            if len(self._wps) == 1:
                return self._wps[0]
            nxt = self._wi + self._dir
            if nxt >= len(self._wps):
                self._dir = -1
                nxt = max(0, self._wi - 1)
            elif nxt < 0:
                self._dir = 1
                nxt = min(len(self._wps) - 1, self._wi + 1)
            self._wi = nxt
            return self._wps[self._wi]
        if not self.loop:
            if self._wi + 1 >= len(self._wps):
                self._at_end = True
                if self.end_turn:
                    self._end_heading = _wrap(self.heading + np.pi)
                return self.xy.copy()
            self._wi += 1
            return self._wps[self._wi]
        self._wi = (self._wi + 1) % len(self._wps)
        return self._wps[self._wi]

    def step(self, dt: float):
        self._step_core(dt)
        if self.face_cb is not None:
            fv = np.asarray(self.face_cb(), dtype=np.float64) - self.xy
            if float(np.hypot(fv[0], fv[1])) > 1e-6:
                self.heading = float(np.arctan2(fv[1], fv[0]))

    def _step_core(self, dt: float):
        dt = float(dt)
        old = self.xy.copy()
        if self._at_end:
            self.vel = np.zeros(2, dtype=np.float64)
            if self.end_turn and self._end_heading is not None:
                diff = _wrap(self._end_heading - self.heading)
                self.heading = _wrap(self.heading + float(np.clip(
                    diff, -self.turn_rate * dt, self.turn_rate * dt)))
            return
        if self._pause_left > 0.0:
            self._pause_left = max(0.0, self._pause_left - dt)
            # 暂停时缓慢转向（原地转身）
            self.vel = np.zeros(2)
            return
        if self._pause_at is not None and not getattr(self, "_did_pause", False) and \
                float(np.linalg.norm(self.xy - self._pause_at)) < 0.28:
            self._did_pause = True
            self._pause_left = self._pause_sec
            self.vel = np.zeros(2)
            return
        if not self._wps:
            self.vel = np.zeros(2)
            return
        d = self.wp - self.xy
        n = float(np.linalg.norm(d))
        if n < 0.20:
            self.wp = self._next_wp()
            if self._at_end:
                self.vel = np.zeros(2)
                return
            d = self.wp - self.xy
            n = float(np.linalg.norm(d))
            if n < 1e-6:
                self.vel = np.zeros(2)
                return
        dirv = d / max(n, 1e-6)
        h_target = float(np.arctan2(dirv[1], dirv[0]))
        diff = _wrap(h_target - self.heading)
        self.heading = _wrap(self.heading + float(np.clip(
            diff, -self.turn_rate * dt, self.turn_rate * dt)))
        step_len = min(self.speed * dt, n)
        self.xy = self.xy + dirv * step_len
        self.vel = (self.xy - old) / max(dt, 1e-6)


# 兼容旧引用（some tools expect FollowTarget-like attrs）
FollowTargetVlog = VlogPerson


# ================================================================ 场景/路径工具
def _reach_on_line(sc, origin, dirv, max_d, margin=0.28, step=0.05):
    """从 origin 沿 dirv 方向找最远的自由点（不越墙/家具）。"""
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(dirv, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    last = o.copy()
    for s in np.arange(step, float(max_d) + 1e-9, step):
        q = o + d * s
        if sc.is_free(q, margin=margin) and segment_free(sc, o, q, margin):
            last = q
        else:
            break
    return last


def _nearest_free(sc, pt, margin=0.35):
    """在场景自由格中找离 pt 最近的点（米）。"""
    p = np.asarray(pt, dtype=np.float64)
    if sc.is_free(p, margin=margin):
        return p.copy()
    b = sc.bounds
    best = None
    best_d = 1e9
    for x in np.arange(b[0] + 0.4, b[1] - 0.4, 0.15):
        for y in np.arange(b[2] + 0.4, b[3] - 0.4, 0.15):
            q = np.array([x, y])
            dd = float(np.hypot(*(q - p)))
            if dd < best_d and sc.is_free(q, margin=margin):
                best, best_d = q, dd
    return best if best is not None else p.copy()


def _bfs_path_points(scene, start, goal, margin=PERSON_R, step=0.25):
    """自由栅格 BFS 路径（点列，米），供人物脚本航点使用。"""
    free = ~_dilate(scene.occ, int(np.ceil(margin / CELL)))
    H, W = free.shape
    gr, gc = scene.w2c(goal)
    gr, gc = int(np.clip(gr, 0, H - 1)), int(np.clip(gc, 0, W - 1))
    if not free[gr, gc]:
        cand = np.argwhere(free)
        if len(cand) == 0:
            return []
        k = int(np.argmin((cand[:, 0] - gr) ** 2 + (cand[:, 1] - gc) ** 2))
        gr, gc = int(cand[k, 0]), int(cand[k, 1])
    dist = np.full((H, W), -1, dtype=np.int32)
    dist[gr, gc] = 0
    q = deque([(gr, gc)])
    while q:
        r0, c0 = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            r1, c1 = r0 + dr, c0 + dc
            if 0 <= r1 < H and 0 <= c1 < W and free[r1, c1] and dist[r1, c1] < 0:
                dist[r1, c1] = dist[r0, c0] + 1
                q.append((r1, c1))
    sr, sc_ = scene.w2c(start)
    sr, sc_ = int(np.clip(sr, 0, H - 1)), int(np.clip(sc_, 0, W - 1))
    pts = []
    cur = np.asarray(start, dtype=np.float64).copy()
    for _ in range(3000):
        if dist[sr, sc_] <= 0:
            break
        best = None
        d0 = dist[sr, sc_]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                r1, c1 = sr + dr, sc_ + dc
                if 0 <= r1 < H and 0 <= c1 < W and dist[r1, c1] >= 0 and dist[r1, c1] < d0:
                    if best is None or dist[r1, c1] < best[0]:
                        best = (dist[r1, c1], r1, c1)
        if best is None:
            break
        sr, sc_ = best[1], best[2]
        w = np.asarray(scene.c2w((sr, sc_)), dtype=np.float64)
        if float(np.linalg.norm(w - cur)) >= step:
            pts.append(w)
            cur = w
    pts.append(np.asarray(goal, dtype=np.float64))
    return pts


def _loop_waypoints(scene, start, rng, n_goals=4):
    """围绕房间的闭合循环航点（BFS 路径拼接，自动绕家具/门洞）。"""
    b = scene.bounds
    cx, cy = 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])
    rx, ry = 0.30 * (b[1] - b[0]), 0.30 * (b[3] - b[2])
    cand = [np.array([cx + rx, cy + ry]), np.array([cx - rx, cy + ry]),
            np.array([cx - rx, cy - ry]), np.array([cx + rx, cy - ry])]
    rng.shuffle(cand)
    visits = [_nearest_free(scene, p, margin=PERSON_R + 0.10) for p in cand]
    # 选一个起点方向：希望在目标前进方向附近；这里只生成闭合路径，顺序由调用方选择
    pts = []
    cur = np.asarray(start, dtype=np.float64)
    for g in visits:
        seg = _bfs_path_points(scene, cur, g, margin=PERSON_R + 0.04, step=0.25)
        if seg:
            pts.extend(seg)
            cur = seg[-1]
    seg = _bfs_path_points(scene, cur, np.asarray(start, dtype=np.float64),
                           margin=PERSON_R + 0.04, step=0.25)
    if seg:
        pts.extend(seg)
    # 去重相邻过近点
    out = []
    for p in pts:
        if not out or float(np.linalg.norm(p - out[-1])) >= 0.22:
            out.append(np.asarray(p, dtype=np.float64))
    return out


def _pick_appearance(rng, used):
    """采样一个在 used 中未出现的上/下装组合。"""
    for _ in range(200):
        up, lo = rng.choice(VLOG_PALETTE, 2, replace=False)
        key = (str(up), str(lo))
        if key not in used:
            used.add(key)
            return {"upper": str(up), "lower": str(lo)}
    return {"upper": "blue", "lower": "yellow"}


def _ray_rect_t(origin, angles, x0, x1, y0, y1, max_range):
    """射线与轴对齐矩形的 slab 求交，返回入点距离（未命中为 max_range+1）。"""
    ox, oy = float(origin[0]), float(origin[1])
    dx = np.cos(angles).astype(np.float64)
    dy = np.sin(angles).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        invx = np.where(np.abs(dx) > 1e-12, 1.0 / np.where(np.abs(dx) > 1e-12, dx, 1.0), np.inf)
        invy = np.where(np.abs(dy) > 1e-12, 1.0 / np.where(np.abs(dy) > 1e-12, dy, 1.0), np.inf)
        tx1 = (x0 - ox) * invx
        tx2 = (x1 - ox) * invx
        ty1 = (y0 - oy) * invy
        ty2 = (y1 - oy) * invy
    txmin = np.minimum(tx1, tx2)
    txmax = np.maximum(tx1, tx2)
    tymin = np.minimum(ty1, ty2)
    tymax = np.maximum(ty1, ty2)
    # 轴平行时的 inf*0 / 0*inf 处理
    par_x = np.abs(dx) <= 1e-12
    par_y = np.abs(dy) <= 1e-12
    txmin = np.where(par_x, np.where((ox < x0) | (ox > x1), np.inf, -np.inf), txmin)
    txmax = np.where(par_x, np.where((ox < x0) | (ox > x1), -np.inf, np.inf), txmax)
    tymin = np.where(par_y, np.where((oy < y0) | (oy > y1), np.inf, -np.inf), tymin)
    tymax = np.where(par_y, np.where((oy < y0) | (oy > y1), -np.inf, np.inf), tymax)
    t_enter = np.maximum(txmin, tymin)
    t_exit = np.minimum(txmax, tymax)
    ok = (t_enter <= t_exit) & (t_exit >= 0.0)
    t = np.where(t_enter > 0.0, t_enter, 0.0)
    return np.where(ok & (t <= float(max_range)), t, float(max_range) + 1.0)


def _ped_rects(scene, peds):
    out = []
    for p in peds:
        r = float(getattr(p, "radius", 0.25))
        r0, c0, r1, c1 = scene.cell_bbox(p.xy, r)
        b = scene.bounds
        out.append((b[0] + c0 * CELL, b[0] + c1 * CELL,
                    b[2] + r0 * CELL, b[2] + r1 * CELL))
    return out


# ================================================================ VlogEnv
class VlogEnv(FollowEnv):
    """正面 Vlog 跟拍环境（继承 FollowEnv 的传感器/运动学/场景，重写任务层）。"""

    def __init__(self, seed=0, want_dist=VLOG_WANT, band=VLOG_BAND,
                 max_steps=600, scenario="front_walk",
                 target_speed=VLOG_TARGET_SPEED, camera_augment=0.25,
                 n_peds=None, layout=None, room_w=None, room_h=None, **kw):
        # 注意：FollowEnv.__init__ 内部会调用 reset()，所以专属属性必须先赋值
        self.vlog_scenario = str(scenario)
        if self.vlog_scenario not in VLOG_SCENARIOS:
            raise ValueError(f"unknown vlog scenario: {scenario}")
        self.want_dist = float(want_dist)
        self.band = (float(band[0]), float(band[1]))
        self.vlog_speed = float(target_speed)
        self._aug_base = float(camera_augment)
        if room_w is not None:
            kw["room_w"] = room_w
        if room_h is not None:
            kw["room_h"] = room_h
        if layout is not None:
            kw["layout"] = layout
        if self.vlog_scenario == "vlog_narrow" and layout is None and \
                room_w is None and room_h is None:
            kw["room_w"] = 2.2
            kw["room_h"] = 13.0
            kw["n_objects_per_room"] = (0, 1)
        elif layout is None and room_w is None and room_h is None:
            # Vlog 正面工作距离 ~3.6 m + 机器人后退空间：用更开阔的 13×11 m 室内场景
            kw["room_w"] = 13.0
            kw["room_h"] = 11.0
            kw["n_objects_per_room"] = (0, 0)
        if n_peds is None:
            n_peds = 2 if self.vlog_scenario in ("vlog_crowd", "vlog_occl") else 0
        self.n_distractors = int(n_peds)
        # 初始默认 0 干扰，实际在 reset 里替换为 VlogPerson
        super().__init__(seed=seed, want_dist=self.want_dist, band=self.band,
                         max_steps=max_steps, scenario="normal",
                         target_speed=self.vlog_speed,
                         camera_augment=camera_augment, n_peds=0, **kw)
        self.cfg["n_peds"] = 0

    # ------------------------------------------------------------ 场景/出生
    def _new_scene(self, seed):
        # FollowEnv._new_scene 会把场景里的红物换色（保证旧红马甲唯一）；
        # Vlog 用调色板外观检测，不依赖场景唯一红，保持父类无副作用即可。
        super()._new_scene(seed)
        self.scene.name = f"vlog_{self.vlog_scenario}_s{seed}"
        # 开阔空房：启用解析射线快路径（仅当场景无家具且自由栅格为单矩形）
        sc = self.scene
        if len(sc.objects) == 0:
            free = (sc.sem == 0)
            rr, cc = np.where(free)
            if rr.size:
                r0, r1, c0, c1 = int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max())
                if bool(free[r0:r1 + 1, c0:c1 + 1].all()) and int(free.sum()) == (r1 - r0 + 1) * (c1 - c0 + 1):
                    b = sc.bounds
                    sc._raycast_rect = (
                        float(b[0] + c0 * CELL), float(b[0] + (c1 + 1) * CELL),
                        float(b[2] + r0 * CELL), float(b[2] + (r1 + 1) * CELL),
                        c0, c1, r0, r1, int(sc.H), int(sc.W), float(b[0]), float(b[2]))

    def _placement(self):
        """为机器人/目标选一个「目标在正前 ~3 m、机器人后方有退行空间」的起始几何。"""
        sc = self.scene
        rng = self.rng
        b = sc.bounds
        d0 = float(np.clip(self.want_dist - 0.15, 3.35, 3.7))
        back_need = 1.2 if self.vlog_scenario == "vlog_narrow" else 1.6
        narrow = self.vlog_scenario == "vlog_narrow"
        if narrow:
            cx = 0.5 * (b[0] + b[1])
            # 长轴：机器人靠中上、目标在其下方，机器人可向上退
            # 尝试几种纵向摆位
            candidates = []
            for ry in np.linspace(b[2] + 0.35 * (b[3] - b[2]),
                                  b[3] - 0.35 * (b[3] - b[2]), 9):
                candidates.append(np.array([cx, ry]))
            rng.shuffle(candidates)
            for robot in candidates:
                for th in (np.pi / 2, -np.pi / 2, 0.0, np.pi):
                    u = np.array([np.cos(th), np.sin(th)])
                    tgt = robot + d0 * u
                    behind = robot - back_need * u
                    if not (sc.is_free(robot, margin=0.32) and
                            sc.is_free(tgt, margin=0.30) and
                            sc.is_free(behind, margin=0.30)):
                        continue
                    if segment_free(sc, robot, tgt, 0.28) and \
                            segment_free(sc, behind, robot, 0.28):
                        return robot, float(th), tgt
        else:
            # 随机试机器人起点 + 朝向，要求目标 3m 可见且后方可退
            best = None
            for _ in range(500):
                robot = np.array([rng.uniform(b[0] + 0.55, b[1] - 0.55),
                                  rng.uniform(b[2] + 0.55, b[3] - 0.55)])
                if not sc.is_free(robot, margin=0.34):
                    continue
                th = float(rng.uniform(-np.pi, np.pi))
                u = np.array([np.cos(th), np.sin(th)])
                tgt = robot + d0 * u
                behind = robot - back_need * u
                if not (sc.is_free(tgt, margin=0.30) and sc.is_free(behind, margin=0.28)):
                    continue
                if not segment_free(sc, robot, tgt, 0.28):
                    continue
                if not segment_free(sc, behind, robot, 0.28):
                    continue
                best = (robot, th, tgt)
                break
            if best is not None:
                return best
        # 兜底：原出生点
        spawn = np.asarray(sc.spawn, dtype=np.float64)
        th = float(sc.spawn_theta)
        u = np.array([np.cos(th), np.sin(th)])
        tgt = _nearest_free(sc, spawn + d0 * u, margin=0.30)
        return spawn, th, tgt

    def _clear_of_target_path(self, q, tgt_xy, min_gap=0.95):
        """把干扰者从被跟随者的走位路径旁推开，避免它把目标卡在路线上。

        取目标航点折线上离 `q` 最近的点；若间距 < `min_gap`，沿「最近点 → q」
        方向推到 `min_gap`（方向退化时用目标起始朝向的侧向）。同时保证推出去
        的点仍在自由空间里。
        """
        q = np.asarray(q, dtype=float)
        wps = [np.asarray(w, dtype=float) for w in
               (getattr(self.target, "_wps", None) or [])]
        if len(wps) < 2:
            wps = [np.asarray(tgt_xy, dtype=float)]
        best_p, best_d = wps[0], float(np.linalg.norm(q - wps[0]))
        for i in range(max(0, len(wps) - 1)):
            a, b = wps[i], wps[min(i + 1, len(wps) - 1)]
            ab = b - a
            l2 = float(ab @ ab)
            t = 0.0 if l2 < 1e-12 else float(np.clip((q - a) @ ab / l2, 0.0, 1.0))
            p = a + t * ab
            dd = float(np.linalg.norm(q - p))
            if dd < best_d:
                best_d, best_p = dd, p
        if best_d >= float(min_gap):
            return q
        vec = q - best_p
        n = float(np.linalg.norm(vec))
        if n < 1e-6:
            th = float(getattr(self.target, "heading", 0.0))
            vec = np.array([-np.sin(th), np.cos(th)], dtype=float)
            n = 1.0
        out = best_p + vec / n * float(min_gap)
        if self.scene.is_free(out, margin=0.32):
            return out
        return _nearest_free(self.scene, out, margin=0.32)

    def _make_distractors(self, robot, theta, tgt_xy, target_app, rng):
        sc = self.scene
        peds = []
        used = {(target_app["upper"], target_app["lower"])}
        u = np.array([np.cos(theta), np.sin(theta)])
        v = np.array([-u[1], u[0]])
        n = self.n_distractors
        for i in range(n):
            # 在目标两侧/前方布置，保持视线可见但制造同色属性干扰
            placed = None
            side = 1 if i % 2 == 0 else -1
            for off_lat, off_fwd in ((0.95 * side, -0.7), (1.25 * side, -0.5),
                                     (1.0 * side, 0.4), (-1.1 * side, -0.3),
                                     (1.5 * side, 0.2)):
                q = tgt_xy + off_lat * v + off_fwd * u
                if sc.is_free(q, margin=0.32) and \
                        float(np.linalg.norm(q - tgt_xy)) > 0.65 and \
                        segment_free(sc, robot, q, 0.28):
                    placed = q
                    break
            if placed is None:
                placed = _nearest_free(sc, robot + 2.5 * u + (1.0 * side) * v,
                                       margin=0.32)
            # 关键：干扰者不能压在被跟随者的走位路线上（否则人物避让会把目标卡死，
            # 目标走不动 → 可见率坍塌，测的就不是「选人」而是「能不能站起来」）
            placed = self._clear_of_target_path(placed, tgt_xy, min_gap=0.95)
            # 外观：尽量与目标共享一个属性以构成混淆
            avail = [c for c in VLOG_PALETTE
                     if c not in (target_app["upper"], target_app["lower"])]
            if i == 0:
                # 干扰者 1：与目标**同款上衣、不同下装**（考上下装组合判别）
                app = {"upper": target_app["upper"], "lower": avail[0]}
            elif i == 1:
                # 干扰者 2：与目标**同款下装、不同上衣**（考完整属性匹配）
                app = {"upper": avail[min(1, len(avail) - 1)],
                       "lower": target_app["lower"]}
            else:
                app = _pick_appearance(rng, used)
            used.add((app["upper"], app["lower"]))
            heading = float(rng.uniform(-np.pi, np.pi))
            p = VlogPerson(placed, heading=heading, appearance=app,
                           height=float(rng.uniform(1.56, 1.84)),
                           speed=0.0, radius=PERSON_R, waypoints=[placed],
                           loop=False, pid=f"d{i}")
            # 遮挡/交错：让第一个干扰者在视线附近横向移动（临时遮挡目标）
            # 端点/路径限制在自由空间内：原来直接写 cross_c±0.7v，在公寓走廊
            # （净宽 ~0.55 m）这类窄场景端点落在墙外 → 行人穿墙、还穿过目标
            if self.vlog_scenario == "vlog_occl" and i == 0:
                cross_c = _nearest_free(sc, robot + 1.7 * u, margin=0.27)
                wp0 = _reach_on_line(sc, cross_c, -v, 0.7, margin=0.27)
                wp1 = _reach_on_line(sc, cross_c, v, 0.7, margin=0.27)
                if float(np.linalg.norm(wp1 - wp0)) >= 0.30:
                    p.xy = wp0.copy()
                    p.set_waypoints([wp1, wp0], loop=True, bounce=False)
                    p.speed = 0.55
                else:
                    p.speed = 0.0
                    p._wps = []
            elif self.vlog_scenario == "vlog_crowd" and i >= 0:
                # 人群：在侧向静止作为同色属性干扰（避免长期完全遮死视线）
                p.speed = 0.0
                p._wps = []
                p._wander = False
            peds.append(p)
        return peds

    def _build_vlog_loop(self, hx=2.2, hy=1.5):
        """围绕房间中心的矩形折线环路（四条直边 + 90° 拐角，BFS 自动避家具）。

        为什么不用圆环：固定前视相机 + 差速底盘的物理约束下，正面机位在
        紧圆弧上需要底盘朝向与视线大角度解耦（无云台做不到）；真实 Vlog
        跟拍也是「直走一段 → 拐角处绕到人前」的折线模式。
        """
        sc = self.scene
        b = sc.bounds
        ckey = (tuple(round(float(v), 3) for v in b), float(hx), float(hy),
                int(sc.W), int(sc.H), int(len(sc.objects)),
                int(zlib.crc32(np.ascontiguousarray(sc.occ).tobytes())))
        if ckey in _VLOG_LOOP_CACHE:
            return [p.copy() for p in _VLOG_LOOP_CACHE[ckey]]
        cx, cy = 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])
        corners = [np.array([cx - hx, cy - hy]), np.array([cx + hx, cy - hy]),
                   np.array([cx + hx, cy + hy]), np.array([cx - hx, cy + hy])]
        corners = [_nearest_free(sc, p, margin=PERSON_R + 0.10) for p in corners]
        pts = []
        cur = corners[0].copy()
        for g in corners[1:] + [corners[0]]:
            seg = _bfs_path_points(sc, cur, g, margin=PERSON_R + 0.03, step=0.25)
            if seg:
                pts.extend(seg)
                cur = seg[-1]
        out = []
        for p in pts:
            if not out or float(np.linalg.norm(p - out[-1])) >= 0.22:
                out.append(np.asarray(p, dtype=np.float64))
        _VLOG_LOOP_CACHE[ckey] = [p.copy() for p in out]
        return out

    def _placement_vlog(self):
        """矩形环路：选「下一拐角 ~1.2m 后到达」的起点 + 正前机位机器人。"""
        sc = self.scene
        rng = self.rng
        if self.vlog_scenario == "front_turn":
            # 一次折返：先朝机器人走 0.8 m，再掉头沿 -dir 走 3.5 m（不重复折返，
            # 否则目标来回振荡周期短于机器人 6 m 绕行取位时间，任务不可完成）
            b = sc.bounds
            cx, cy = 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])
            d0_f = float(np.clip(self.want_dist - 0.15, 2.95, 3.25))
            cand = [(np.array([1.0, 0.0]), cx + 0.2, cy),
                    (np.array([-1.0, 0.0]), cx - 0.2, cy),
                    (np.array([0.0, 1.0]), cx, cy + 0.2),
                    (np.array([0.0, -1.0]), cx, cy - 0.2)]
            rng.shuffle(cand)
            for u, stx, sty in cand:
                p0 = np.array([stx, sty], dtype=float)
                p1 = p0 + 0.8 * u
                new_front = p1 - self.want_dist * u
                robot = p0 + d0_f * u
                pts = [robot, p0, p1, new_front]
                if not all(sc.is_free(q, margin=0.30) for q in pts):
                    continue
                if not (segment_free(sc, robot, p0, 0.28) and
                        segment_free(sc, p0, p1, 0.28)):
                    continue
                wps = [p0.copy(), p1.copy()]
                h_t = float(np.arctan2(u[1], u[0]))
                theta = float(_wrap(np.arctan2(p0[1] - robot[1],
                                               p0[0] - robot[0])))
                return robot, theta, p0, h_t, wps, False, False
            return None
        loop = self._build_vlog_loop()
        if len(loop) < 8:
            return None
        N = len(loop)
        d0 = float(np.clip(self.want_dist - 0.15, 2.95, 3.25))
        # 方向向量
        def _dir_at(i, sign):
            p0 = loop[i]
            p1 = loop[(i + sign) % N]
            dv = p1 - p0
            nv = float(np.linalg.norm(dv))
            return p0, (dv / nv if nv > 1e-6 else np.array([1.0, 0.0]))
        # 找拐角并计算相邻拐角之间的边长
        corners = []
        for i in range(N):
            _, d0v = _dir_at((i - 1) % N, 1)
            _, d1v = _dir_at(i, 1)
            if float(np.dot(d0v, d1v)) < np.cos(np.deg2rad(35.0)):
                corners.append(i)
        if len(corners) < 2:
            corners = [0, N // 2]
        seg_len = []
        for k in range(len(corners)):
            a = corners[k]
            b = corners[(k + 1) % len(corners)]
            if b <= a:
                b += N
            acc = 0.0
            for j in range(a, b):
                acc += float(np.linalg.norm(loop[(j + 1) % N] - loop[j % N]))
            seg_len.append(acc)
        # 选一个拐角 c：其出边足够长（≥3.2m，方便转弯后重新取位），起点在入边拐角前 1.2–2.2m
        order = list(range(N))
        rng.shuffle(order)
        chosen = None
        for sign in (1, -1):
            for i in order:
                p0, dirv = _dir_at(i, sign)
                # 走到下一个拐角的距离与再下一个拐角之后出边长度
                acc = 0.0
                j = i
                c_idx = None
                for _ in range(N):
                    nj = (j + sign) % N
                    acc += float(np.linalg.norm(loop[nj] - loop[j]))
                    _, dv1 = _dir_at(j, sign)
                    _, dv2 = _dir_at(nj, sign)
                    if float(np.dot(dv1, dv2)) < np.cos(np.deg2rad(25.0)):
                        c_idx = nj
                        break
                    j = nj
                if not (0.55 <= acc <= 1.15):
                    continue
                # 拐角之后的边长（沿 sign 方向查找下一个拐角）
                lout = 0.0
                j = c_idx if c_idx is not None else i
                for _ in range(N):
                    nj = (j + sign) % N
                    lout += float(np.linalg.norm(loop[nj] - loop[j]))
                    _, dv1 = _dir_at(j, sign)
                    _, dv2 = _dir_at(nj, sign)
                    if float(np.dot(dv1, dv2)) < np.cos(np.deg2rad(25.0)):
                        break
                    j = nj
                if lout < 3.4:
                    continue
                robot = p0 + d0 * dirv
                if not (sc.is_free(robot, margin=0.34) and
                        segment_free(sc, robot, p0, 0.28)):
                    continue
                ahead = robot + min(1.8, acc + 0.4) * dirv
                if not sc.is_free(ahead, margin=0.28):
                    continue
                chosen = (p0, dirv, robot, i, sign)
                break
            if chosen:
                break
        if chosen is None:
            for i in order:
                for sign in (1, -1):
                    p0, dirv = _dir_at(i, sign)
                    robot = p0 + d0 * dirv
                    if sc.is_free(robot, margin=0.34) and segment_free(sc, robot, p0, 0.28):
                        chosen = (p0, dirv, robot, i, sign)
                        break
                if chosen:
                    break
        if chosen is None:
            return None
        p0, dirv, robot, idx, sign = chosen
        N = len(loop)
        wps = [p0.copy()]
        for k in range(1, N + 1):
            wps.append(loop[(idx + sign * k) % N].copy())
        bounce = (self.vlog_scenario == "front_turn")
        if bounce:
            # 走 ~1.5 m 后折返，制造 90°/180° 掉头（机器必须重新绕到人前）
            acc = 0.0
            cut = len(wps)
            for k in range(1, len(wps)):
                acc += float(np.linalg.norm(wps[k] - wps[k - 1]))
                if acc >= 0.8:
                    cut = k + 1
                    break
            wps = wps[:cut]
        h_t = float(np.arctan2(dirv[1], dirv[0]))
        theta = float(_wrap(np.arctan2(p0[1] - robot[1], p0[0] - robot[0])))
        return robot, theta, p0, h_t, wps, (not bounce), bounce

    def _longest_free_line(self, min_len=6.6, step=0.20):
        """带家具布局里找最长可通行直线段 `(A, B, length)`，供正面跟拍走位。

        公寓/办公室/教室这类户型没有 13×11 m 的开阔房：正面跟拍需要 3.25 m
        基线机位距离，摆在任何一个房间里，目标走不到半步就被墙挡住——
        网页演示里看起来「人根本没动」。这里在户型内扫一条最长的自由直
        线（公寓对应东西向走廊），把「目标迎面走来 + 机器人倒退跟拍」整段
        放到这条通道上，目标就能连续走 3 m 以上。
        """
        sc = self.scene
        b = sc.bounds
        key = (tuple(round(float(v), 3) for v in b), int(sc.W), int(sc.H),
               int(len(sc.objects)), float(step), float(min_len))
        if key in _VLOG_LINE_CACHE:
            return _VLOG_LINE_CACHE[key]
        xs = np.arange(b[0] + 0.30, b[1] - 0.30 + 1e-9, step)
        ys = np.arange(b[2] + 0.30, b[3] - 0.30 + 1e-9, step)
        best = None
        for axis in (0, 1):
            outer = ys if axis == 0 else xs
            inner = xs if axis == 0 else ys
            for c in outer:
                run0 = None
                for i in range(len(inner) + 1):
                    if i < len(inner):
                        p = (np.array([inner[i], c]) if axis == 0
                             else np.array([c, inner[i]]))
                        ok = bool(sc.is_free(p, margin=0.30))
                    else:
                        ok = False
                    if ok and run0 is None:
                        run0 = i
                    elif not ok and run0 is not None:
                        length = (i - run0) * step
                        if length >= min_len and (best is None or length > best[2]):
                            if axis == 0:
                                A = np.array([inner[run0], c], float)
                                B = np.array([inner[i - 1], c], float)
                            else:
                                A = np.array([c, inner[run0]], float)
                                B = np.array([c, inner[i - 1]], float)
                            best = (A, B, float(length))
                        run0 = None
        _VLOG_LINE_CACHE[key] = best
        return best

    def _placement_layout_line(self):
        """带家具布局（网页演示）：沿最长直线通道摆「正面跟拍」起点与走位。

        returns 与 `_placement_vlog` 相同的 7 元组；找不到 ≥6.6 m 的直通道
        （小户型）时返回 None，由 layout_mode 原走位兜底。
        """
        line = self._longest_free_line()
        if line is None:
            return None
        A, B, L = line
        u = (B - A) / max(L, 1e-9)
        # 机器人距 A 端 3.35 m（身后留 3 m+ 后退空间），目标在其前方
        # want_dist 处、面朝机器人；目标沿通道迎面走近约 3.2 m，机器人在前
        # 倒退跟拍。走到 A 端附近时目标停在带内（≈ want_dist+0.15 m）。
        robot = A + u * 3.35
        theta = float(np.arctan2(u[1], u[0]))
        tgt = robot + u * self.want_dist
        end = A + u * (self.want_dist + 0.15)
        sc = self.scene
        for p in (robot, tgt, end):
            if not sc.is_free(p, margin=0.30):
                return None
        if not segment_free(sc, A, tgt, 0.26):
            return None
        # 机器人倒退通道（A→robot）要留够横向余量：教室等窄过道会让
        # 车体卡住、目标甩出视野（实测教室内后退 0 步、碰撞 100+），
        # 这类布局退回原 layout_mode 走位。
        for d in np.arange(0.0, 3.50, 0.20):
            if not sc.is_free(A + u * d, margin=0.34):
                return None
        h0 = float(np.arctan2(-u[1], -u[0]))
        wps = [tgt.copy(), end.copy()]
        return robot, theta, tgt, h0, wps, False, False

    def _make_target_path(self, robot, theta, tgt, target, rng):
        """按场景给目标设置航点脚本（保证目标在自由空间内移动）。"""
        sc = self.scene
        u = np.array([np.cos(theta), np.sin(theta)])
        if self.vlog_scenario == "vlog_narrow":
            # 走廊内沿长轴朝机器人走来；机器人朝后（+u? 机器人面向目标 +u）退行
            back_room = 4.2
            far = robot - back_room * u
            # 目标从 tgt 朝 -u（走向机器人）再越过一点；若被挡则缩短
            end = tgt
            for dist in (3.2, 2.6, 2.0, 1.4):
                q = tgt - dist * u
                if sc.is_free(q, margin=0.30) and segment_free(sc, tgt, q, 0.28):
                    end = q
                    break
            target.set_waypoints([end, tgt], loop=False, bounce=True, start_idx=0)
            return
        if self.vlog_scenario == "front_turn":
            # 沿视线前后折返，制造 180° 转身（机器人必须重新绕到人前）
            p_far = tgt
            for dist in (3.0, 2.5, 2.0, 1.5):
                q = robot - dist * u
                if sc.is_free(q, margin=0.30) and segment_free(sc, robot - 0.3 * u, q, 0.28):
                    p_far = q
                    break
            p_back = tgt
            for dist in (1.2, 0.8, 0.5):
                q = tgt + dist * u
                if sc.is_free(q, margin=0.30) and segment_free(sc, tgt, q, 0.28):
                    p_back = q
                    break
            # 路径：从 target 起点走向 p_far（经过机器人一侧），再返回 p_back
            wps = [p_far, p_back]
            target.set_waypoints(wps, loop=False, bounce=True, start_idx=0)
            return
        # 其余：围绕房间的闭合循环（拐角/绕家具/穿门洞）
        lw = _loop_waypoints(sc, target.xy, rng, n_goals=4)
        if len(lw) >= 4:
            # 让初始前进方向尽量朝向机器人（形成正面起步）
            to_robot = robot - target.xy
            to_robot = to_robot / max(np.linalg.norm(to_robot), 1e-6)
            best = lw
            best_score = -2.0
            for seq in (lw, list(reversed(lw))):
                # 找 seq 中第一个距起点>0.5m 的点，用其方向评分
                sc_ = -2.0
                for p in seq:
                    vec = p - target.xy
                    nv = float(np.linalg.norm(vec))
                    if nv > 0.5:
                        sc_ = float(np.dot(vec / nv, to_robot))
                        break
                # 轮转起点不影响朝向：用整条序列
                if sc_ > best_score:
                    best_score = sc_
                    best = seq
            target.set_waypoints(best, loop=True, bounce=False, start_idx=0)
        else:
            target.set_waypoints([tgt], loop=False, bounce=False)

    def reset(self, seed=None, level=None):
        cfg = self.cfg
        if seed is None:
            seed = self.seed + self._ep
        seed = int(seed)
        self._ep += 1
        self._new_scene(seed)
        # 重新播种本回合专用 rng（与场景一致，避免策略历史影响任务）
        rng = self.rng
        h0 = None
        loop_ok = False
        layout_mode = False
        if self.vlog_scenario == "vlog_narrow":
            robot, theta, tgt_xy = self._placement()
        else:
            # 先看是不是有家具/多房间布局（公寓/办公室/教室/家庭单间）：
            # 这类场景无法容纳 3.25 m 机位绕整屋折线，改用「目标迎面短走 1.1 m
            # 后停步面向机器人」的直线正面跟拍，保证网页演示中人物可见、不撞墙。
            pv = None
            if len(self.scene.objects) == 0:
                pv = self._placement_vlog()
            if pv is not None:
                robot, theta, tgt_xy, h0, wps, loop_f, bounce_f = pv
                loop_ok = True
            else:
                layout_mode = True
                pv = self._placement_layout_line()
                if pv is not None:
                    robot, theta, tgt_xy, h0, wps, loop_f, bounce_f = pv
                    loop_ok = True
                else:
                    robot, theta, tgt_xy = self._placement()
        # 外观：目标一种组合；干扰者由 _make_distractors 采样
        target_app = _pick_appearance(rng, set())
        # 身高（vlog_height 无单独场景时按场景随机 1.52–1.86；其余 1.66–1.78）
        if self.vlog_scenario == "vlog_narrow":
            t_h = 1.72
        else:
            t_h = float(rng.uniform(1.66, 1.80))
        # 指令在目标外观确定后生成
        self.instruction = generate_instruction(target_app)
        # 目标初始朝向：默认面向机器人（正面起步）
        if h0 is None:
            to_robot = robot - tgt_xy
            h0 = float(np.arctan2(to_robot[1], to_robot[0])) if np.linalg.norm(to_robot) > 1e-6 else theta + np.pi
        # 目标
        target = VlogPerson(tgt_xy, heading=h0, appearance=target_app,
                            height=t_h, speed=self.vlog_speed,
                            radius=PERSON_R, waypoints=[tgt_xy],
                            loop=False, pid="target")
        if loop_ok:
            target.set_waypoints(wps, loop=loop_f, bounce=bounce_f, start_idx=0)
            if layout_mode:
                # 带家具布局的直通道演示：目标行走速度提到肉眼可见
                # （正式无家具开阔房口径不变，仍是 self.vlog_speed）
                target.speed = max(target.speed, VLOG_LAYOUT_SPEED)
        elif layout_mode:
            # 带家具布局：目标沿机器人视线**往返踱步**（迎面走近 1.1 m → 退回
            # 原位附近 → 再走近…），且行走全程面向机器人（face_cb，「被拍的人
            # 对着镜头走位」）。此前走完 1.1 m 就原地站到回合结束——「人没动」。
            # 备选方案实测均不可用：随机小回路把人引到家具背后/机器人怀里
            # （FrontTCR 0.22、碰撞 153 次）；绕机器人弧线则让机器人横移避让
            # 连续撞家具（碰撞 411 次）。往返踱步来回 retracing 同一条已验证
            # 无障的视线直线，机器人沿它进退即可；face_cb 保证全程正面。
            # 只影响网页带家具布局（layout_mode），正式无家具开阔房口径不变。
            u = np.array([np.cos(h0), np.sin(h0)])     # 人初始朝向 = 指向机器人
            # 有限走位链（沿视线）：迎面走近到 ≈3.05 m → 退回到 ≈3.8 m → 停住
            # 面向镜头。全程在 2.85–3.9 m 带内（机器人原地微调即可），走位距离
            # 0.3–0.75 m 肉眼可见。此前无限踱步会触发 relocate 重定位过冲
            # （移动中感知朝向估计翻转，机器人越过人、dist 掉到 0.6 m）；
            # 原始「走 1.1 m 站桩」则被反馈为「人没动」。
            # face_cb 固定面向机器人出生点：停止后仍面向镜头，朝向恒定 →
            # 感知朝向估计稳定 → 机位点不漂移。只用网页带家具布局
            # （layout_mode），正式无家具开阔房口径不变。
            d0 = float(np.linalg.norm(tgt_xy - robot))
            if self.vlog_scenario == "front_turn":
                # front_turn 的语义是「迎面走近→停步→转身 180°」，不强制面向
                p_end = tgt_xy + min(1.1, max(0.0, d0 - 2.6)) * u
                if self.scene.is_free(p_end, margin=0.28) and \
                        segment_free(self.scene, tgt_xy, p_end, 0.26):
                    target.set_waypoints([tgt_xy.copy(), p_end.copy()],
                                         loop=False, bounce=False, start_idx=0)
                else:
                    target.set_waypoints([tgt_xy.copy()], loop=False,
                                         bounce=False, start_idx=0)
            else:
                def _leg(dist_out):
                    # 沿视线取一点：dist_out>0 朝机器人、<0 远离；逐级缩短直到
                    # 自由，全挡返回 None
                    for a in (dist_out, 0.75 * dist_out, 0.5 * dist_out,
                              0.25 * dist_out):
                        if abs(a) < 1e-6:
                            continue
                        q = tgt_xy + a * u
                        if self.scene.is_free(q, margin=0.28) and \
                                segment_free(self.scene, tgt_xy, q, 0.26):
                            return q.copy()
                    return None
                a_in = min(1.1, max(0.0, d0 - 3.05))       # 走近段（不破下带）
                a_out = min(0.5, max(0.15, 3.8 - d0))      # 退回段（不破上带）
                q1 = _leg(a_in) if a_in >= 0.15 else None
                q1 = q1 if q1 is not None else tgt_xy.copy()
                # 退回段从 tgt_xy（原位）向外测，避免叠在走近段上
                q2 = _leg(-a_out) if a_out >= 0.15 else None
                wps = [tgt_xy.copy(), q1]
                if q2 is not None:
                    wps.append(q2)
                if float(np.max([np.linalg.norm(w - tgt_xy) for w in wps])) >= 0.2:
                    target.set_waypoints(wps, loop=False, bounce=False,
                                         start_idx=0)
                    target.face_cb = lambda: np.asarray(robot, dtype=float)
                else:
                    # 走位空间被家具完全堵死 → 退回原地站桩（原行为）
                    target.set_waypoints([tgt_xy.copy()], loop=False,
                                         bounce=False, start_idx=0)
        else:
            self._make_target_path(robot, theta, tgt_xy, target, rng)
        if self.vlog_scenario == "front_turn":
            target.loop = False
            target.bounce = False
            target.end_turn = True
        self.layout_mode = bool(layout_mode)
        self.target = target
        # 干扰行人（VlogPerson 替代默认 Pedestrian）
        self.peds = self._make_distractors(robot, theta, tgt_xy, target_app, rng)
        # 机器人位姿
        self.pose = np.array([robot[0], robot[1], theta], dtype=np.float64)
        self.task = {"level": "follow_vlog", "obj_index": 0,
                     "instruction": self.instruction,
                     "goal": target.xy.copy()}
        self.last_action = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.path_len = 0.0
        self.n_collide = 0
        self.traj = [self.pose[:2].copy()]
        self.done = False
        self.start_xy = self.pose[:2].copy()
        self._gimg = None
        d0 = float(np.linalg.norm(target.xy - self.pose[:2]))
        self.d0 = self.min_dist = self.prev_dist = d0
        self.d_surf = float("nan")
        self.lstar = float(d0)
        self.obs_log = []
        self._view_cmd = (0.0, 0.0, 1.0)
        self.view_cmd = (0.0, 0.0, 1.0)
        self._policy_sel_xy = None
        self._init_sel_done = False
        self._init_sel_correct = None
        self._wrong_sel_steps = 0
        # 相机光照（复用 E11 场景光照旋钮；Vlog 默认正常）
        cfg["camera_augment"] = self._aug_base
        lit = {"normal": dict(glare=0.0, gloss=0.0, exposure=1.0)}
        if self.vlog_scenario == "vlog_light":
            # 逆光/低曝光的轻度压力（保持任务可执行，边界见 E22/E24 文档）
            cfg["exposure"] = 0.85
            cfg["glare"] = 0.15
            cfg["gloss"] = 0.0
            cfg["flat_wall"] = False
        else:
            cfg["glare"] = 0.0
            cfg["gloss"] = 0.0
            cfg["exposure"] = 1.0
            cfg["flat_wall"] = False
        cfg["light_dir"] = None
        obs = self._obs()
        self._last_obs = obs
        return obs

    # ------------------------------------------------------------ 观测
    def _dyn_obs(self):
        return list(getattr(self, "peds", []) or [])

    def _obs(self):
        cfg = self.cfg
        peds_render = [self.target] + list(getattr(self, "peds", []) or [])
        img = render(self.scene, self.pose, peds_render,
                     width=cfg["obs_size"][0], height=cfg["obs_size"][1],
                     light_dir=cfg.get("light_dir"),
                     light_strength=cfg.get("light_strength", 1.0),
                     glare=cfg.get("glare", 0.0), gloss=cfg.get("gloss", 0.0),
                     exposure=cfg.get("exposure", 1.0),
                     flat_wall=cfg.get("flat_wall", False))
        if cfg["camera_augment"] > 0:
            img = photometric_augment(img, self.rng, strength=cfg["camera_augment"])
        dyn = self._dyn_obs()
        if getattr(self.scene, "_raycast_rect", None) is not None:
            # 开阔空房快路径：墙体解析求交 + 干扰行人占据格矩形求交（语义与 DDA 网格一致）
            n_beams = int(cfg["lidar_beams"])
            ang = np.linspace(-np.pi, np.pi, n_beams, endpoint=False) + self.pose[2]
            d, _, _, _ = raycast_vlog(self.scene, self.pose[:2], ang, (), max_range=LIDAR_MAX_RANGE)
            for (x0, x1, y0, y1) in _ped_rects(self.scene, dyn):
                t = _ray_rect_t(self.pose[:2], ang, x0, x1, y0, y1, LIDAR_MAX_RANGE)
                d = np.minimum(d, t)
            d = np.clip(d, 0.0, LIDAR_MAX_RANGE)
            if cfg["lidar_noise"] > 0:
                d = np.clip(d + self.rng.normal(0, cfg["lidar_noise"], d.shape),
                            0.05, LIDAR_MAX_RANGE)
            lid = np.minimum(d, LIDAR_MAX_RANGE)
        else:
            lid = lidar_scan(self.scene, self.pose, n_beams=cfg["lidar_beams"],
                             noise_std=cfg["lidar_noise"], rng=self.rng,
                             grid=occ_with_peds(self.scene, dyn))
        state = np.concatenate([self.pose, self.last_action]).astype(np.float32)
        return {"image": img, "lidar": lid.astype(np.float32), "state": state,
                "instruction": self.instruction, "task_level": "follow_vlog",
                "gt_target": np.asarray(self.target.xy, float).copy()}

    # ------------------------------------------------------------ 真值可见性
    def _target_visible_gt_vlog(self):
        """真值可见性：激光/遮挡用全部障碍（含家具与干扰行人）。"""
        v = np.asarray(self.target.xy, float) - self.pose[:2]
        d = float(np.hypot(*v))
        if d < 0.35 or d > LIDAR_MAX_RANGE:
            return False
        a = float(np.arctan2(v[1], v[0]) - self.pose[2])
        a = _wrap(a)
        if abs(a) > np.deg2rad(CAMERA_HFOV_DEG) / 2:
            return False
        ang1 = np.array([np.arctan2(v[1], v[0])])
        mr = max(0.05, d - 0.08)
        if getattr(self.scene, "_raycast_rect", None) is not None:
            dist, h, _, _ = raycast_vlog(self.scene, self.pose[:2], ang1, (), max_range=mr)
            if bool(h[0]):
                return False
            for (x0, x1, y0, y1) in _ped_rects(self.scene, self._dyn_obs()):
                if float(_ray_rect_t(self.pose[:2], ang1, x0, x1, y0, y1, mr)[0]) <= mr:
                    return False
            return True
        dist, h, _, _ = raycast_vlog(self.scene, self.pose[:2], ang1,
                                     self._dyn_obs(), max_range=mr)
        return not bool(h[0])

    def safe_front_point(self, tx, ty, heading, want):
        """目标前方机位点；若落在墙/家具内或视线被挡，沿朝向缩短或侧偏找可用点。

        开阔空房下第一步即返回原 `target + want·[cos h, sin h]`（与正式实验口径一致）；
        仅在公寓/办公室/教室等有家具布局里做几何夹取，供网页演示使用。
        """
        tgt = np.array([float(tx), float(ty)], dtype=float)
        for d in np.linspace(float(want), 1.8, 8):
            p = tgt + float(d) * np.array([np.cos(heading), np.sin(heading)])
            if self.scene.is_free(p, margin=0.30) and \
                    segment_free(self.scene, tgt, p, 0.26):
                return p
        for d in np.linspace(float(want), 1.8, 6):
            for off in (0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.57, -1.57):
                a = float(heading) + off
                p = tgt + float(d) * np.array([np.cos(a), np.sin(a)])
                if self.scene.is_free(p, margin=0.30) and \
                        segment_free(self.scene, tgt, p, 0.26):
                    return p
        return tgt + float(want) * np.array([np.cos(heading), np.sin(heading)])

    # ------------------------------------------------------------ 逐回合人脸几何
    def face_geometry(self):
        """真值目标脸部在原始相机中的几何（仅供 metrics 与 oracle 上臂）。"""
        t = self.target
        rel = np.asarray(t.xy, float) - self.pose[:2]
        d = float(np.hypot(*rel))
        bearing = float(_wrap(np.arctan2(rel[1], rel[0]) - self.pose[2]))
        th = float(self.pose[2])
        fwd = d * np.cos(bearing)
        lat = d * np.sin(bearing)
        face_z = float(t.height) * 0.895
        y = face_z - CAMERA_HEIGHT
        W, H = self.cfg["obs_size"]
        f = (W / 2.0) / np.tan(np.deg2rad(CAMERA_HFOV_DEG) / 2.0)
        cx, cy = (W - 1) / 2.0, H / 2.0
        if fwd <= 1e-6:
            d_raw = np.array([0.0, 0.0, 1.0])
            u = v = float("nan")
        else:
            d_raw = np.array([lat, y, fwd], dtype=np.float64)
            d_raw /= max(np.linalg.norm(d_raw), 1e-12)
            u = cx + f * lat / fwd
            v = cy - f * y / fwd
        # 头部框角点（世界；与渲染头部带 0–17% 身高一致）
        head_w = 0.18   # 头宽 0.18 m（半宽 0.09）
        corners = []
        for sx in (-0.5, 0.5):
            for zz in (t.height, t.height * (1.0 - 0.17)):
                zc = zz - CAMERA_HEIGHT
                xx = lat + sx * head_w
                if fwd > 1e-6:
                    uu = cx + f * xx / fwd
                    vv = cy - f * zc / fwd
                else:
                    uu = vv = float("nan")
                corners.append((float(uu), float(vv), float(fwd)))
        # 正面角：目标朝向 vs 目标→机器人
        to_robot = float(np.arctan2(self.pose[1] - t.xy[1],
                                    self.pose[0] - t.xy[0]))
        frontal_deg = float(np.rad2deg(_ang_diff(to_robot, t.heading)))
        z_face = float(fwd)
        if z_face > 1e-6:
            elev_deg = float(np.rad2deg(np.arctan2(y, z_face)))
        else:
            elev_deg = float("nan")
        head_px_h = float(f * (0.17 * t.height) / max(z_face, 1e-3)) if z_face > 1e-6 else 0.0
        # 原始画面是否完整容纳头部框
        corners_ok = all(np.isfinite(a) and np.isfinite(b) and c > 1e-6 and
                         0.0 <= a <= W - 1 and 0.0 <= b <= H - 1
                         for a, b, c in corners)
        return {
            "dist": d, "bearing": bearing, "fwd": fwd, "lat": lat,
            "face_z": face_z, "u_face": float(u), "v_face": float(v),
            "d_raw": d_raw, "corners": corners, "corners_in_raw": bool(corners_ok),
            "frontal_deg": frontal_deg,
            "front_ok": bool(frontal_deg <= VLOG_FRONT_TOL_DEG),
            "elev_deg": elev_deg, "head_px_h": head_px_h,
        }

    # ------------------------------------------------------------ 单步
    def step(self, action):
        assert not self.done, "episode 已结束，请先 reset()"
        cfg = self.cfg
        dt = float(cfg["dt"])
        a = np.clip(np.asarray(action, dtype=np.float64),
                    [-cfg["v_max"], -cfg["w_max"]],
                    [cfg["v_max"], cfg["w_max"]])
        self.last_action = a.astype(np.float32)
        v, w = float(a[0]), float(a[1])
        th = float(self.pose[2])
        nx = self.pose[0] + v * np.cos(th) * dt
        ny = self.pose[1] + v * np.sin(th) * dt
        nth = _wrap(th + w * dt)
        dyn = self._dyn_obs() + [self.target]     # 机器人也不能穿进被跟随者身体
        moved = False
        if is_free_dyn(self.scene, (nx, ny), dyn, ROBOT_RADIUS * 0.6):
            self.pose = np.array([nx, ny, nth])
            self.path_len += float(np.hypot(nx - self.pose[0] + v * np.cos(th) * dt, 0.0))
            moved = True
        else:
            # 碰撞：原地只转向（与 FollowEnv 一致）
            self.pose = np.array([self.pose[0], self.pose[1], nth])
            self.n_collide += 1
        # 目标与干扰行人运动（人物↔人物、人物↔机器人都不穿模）
        self._step_person_clear(self.target, dt)
        for p in self.peds:
            self._step_person_clear(p, dt)
        self.steps += 1
        self.traj.append(self.pose[:2].copy())

        # ---- 指标记账（真值）----
        g = self.face_geometry()
        d = g["dist"]
        bearing = g["bearing"]
        visible = bool(self._target_visible_gt_vlog())
        in_band = bool(self.band[0] <= d <= self.band[1])
        front_ok = g["front_ok"]
        raw_face_in = bool(visible and g["corners_in_raw"] and
                           0 <= g["u_face"] <= cfg["obs_size"][0] - 1 and
                           0 <= g["v_face"] <= cfg["obs_size"][1] - 1)
        # 视角/构图（虚拟相机）
        yaw_v, pitch_v, zoom_v = getattr(self, "_view_cmd", (0.0, 0.0, 1.0))
        W, H = cfg["obs_size"]
        req_yaw, req_pitch = solve_view_for_target(
            g["d_raw"], VLOG_VIEW_UV[0] * W, VLOG_VIEW_UV[1] * H,
            W, H, CAMERA_HFOV_DEG, zoom=float(zoom_v))
        u_v, v_v, in_front = view_errors(g["d_raw"], yaw_v, pitch_v, zoom_v,
                                         W, H, CAMERA_HFOV_DEG)
        center_err = 1.0
        if in_front and np.isfinite(u_v):
            du = (u_v - VLOG_VIEW_UV[0] * W) / W
            dv = (v_v - VLOG_VIEW_UV[1] * H) / H
            center_err = float(np.hypot(du, dv))
        face_scale_err = 1.0
        if g["head_px_h"] > 0:
            delivered_h = g["head_px_h"] * float(zoom_v)
            face_scale_err = float(abs(delivered_h - 0.18 * H) / (0.18 * H))
        # 虚拟输出有效区域（粗网格采样：原始 FOV 内有效像素占比）
        valid_frac = _virtual_valid_frac(yaw_v, pitch_v, zoom_v, W, H,
                                         CAMERA_HFOV_DEG)
        # 交付画面头部角点是否仍在框内（近似的虚拟投影）
        delivered_in = raw_face_in
        if raw_face_in:
            r_c, u_c, f_c = camera_axes(yaw_v, pitch_v)
            f_v, cxo, cyo = intrinsics(
                W, H, CAMERA_HFOV_DEG, float(zoom_v))
            for cu, cv, _z in g["corners"]:
                if not (np.isfinite(cu) and np.isfinite(cv)):
                    delivered_in = False; break
                dir_c = pixel_to_dir(cu, cv, W, H, CAMERA_HFOV_DEG)
                xv, yv, zv = float(dir_c @ r_c), float(dir_c @ u_c), float(dir_c @ f_c)
                if zv <= 1e-6:
                    delivered_in = False; break
                uu = cxo + f_v * xv / zv
                vv = cyo - f_v * yv / zv
                if not (0 <= uu <= W - 1 and 0 <= vv <= H - 1):
                    delivered_in = False; break
        composition_ok = bool(
            raw_face_in and front_ok and in_front and
            center_err <= 0.14 and face_scale_err <= 0.40 and
            valid_frac >= 0.75)
        # 策略选人是否正确（策略通过 act 里的 env._policy_sel_xy 上报估计位置）
        sel = getattr(self, "_policy_sel_xy", None)
        sel_ok = None
        if sel is not None:
            sel_err = float(np.linalg.norm(np.asarray(sel, float) - self.target.xy))
            sel_ok = bool(sel_err <= 0.85)
            if not self._init_sel_done:
                self._init_sel_done = True
                self._init_sel_correct = sel_ok
            if not sel_ok:
                self._wrong_sel_steps += 1
        self._policy_sel_xy = None
        self._view_cmd = (0.0, 0.0, 1.0)

        self.obs_log.append({
            "dist": d, "bearing": bearing, "visible": int(visible),
            "in_band": int(in_band), "front_ok": int(front_ok),
            "raw_face_in": int(raw_face_in),
            "delivered_in": int(delivered_in),
            "center_err": center_err, "face_scale_err": face_scale_err,
            "pitch_err": abs(float(pitch_v) - float(req_pitch)),
            "pitch_req": float(req_pitch), "pitch_used": float(pitch_v),
            "yaw_used": float(yaw_v), "zoom_used": float(zoom_v),
            "elev_deg": g["elev_deg"], "frontal_deg": g["frontal_deg"],
            "valid_frac": float(valid_frac),
            "composition_ok": int(composition_ok),
            "sel_ok": -1 if sel_ok is None else int(sel_ok),
        })
        self.prev_dist = d
        self.min_dist = min(self.min_dist, d)
        timeout = self.steps >= cfg["max_steps"]
        self.done = bool(timeout)
        info = {"dist": d, "bearing": bearing, "visible": visible,
                "in_band": in_band, "front_ok": front_ok,
                "frontal_deg": g["frontal_deg"], "face_clipped": not g["corners_in_raw"],
                "view_pitch_err": abs(float(pitch_v) - float(req_pitch)),
                "pitch_used": float(pitch_v), "pitch_req": float(req_pitch),
                "composition_ok": composition_ok,
                "success": bool(visible and in_band and front_ok and raw_face_in),
                "timeout": bool(timeout), "n_collide": self.n_collide,
                "level": "follow_vlog", "instruction": self.instruction,
                "sel_xy": None if sel is None else [float(sel[0]), float(sel[1])]}
        return self._obs(), 0.0, self.done, info

    # ------------------------------------------------------------ 人物互相避让（不穿模）
    def _people(self):
        return [self.target] + list(getattr(self, "peds", []) or [])

    def _person_overlaps(self, p, xy):
        """人物 p 站在 xy 处是否与机器人或其他人物的身体重叠（圆-圆）。"""
        r = float(getattr(p, "radius", PERSON_R))
        rb = np.asarray(self.pose[:2], dtype=np.float64)
        if float(np.hypot(*(np.asarray(xy) - rb))) < r + ROBOT_RADIUS + 0.05:
            return True
        for q in self._people():
            if q is p:
                continue
            rq = float(getattr(q, "radius", PERSON_R))
            if float(np.hypot(*(np.asarray(xy) - q.xy))) < r + rq + 0.04:
                return True
        return False

    def _step_person_clear(self, p, dt):
        """走一步人物脚本运动，但不允许穿进机器人/别人的身体（穿模）。

        先按原逻辑走一步；若新位置会与别人重叠（原来没重叠）→ 试侧向
        让行（把这一步位移转 ±45°/±90°），都不行就原地等一步。
        """
        old = p.xy.copy()
        if p is self.target:
            self.target.step(dt)
        else:
            self._step_ped(p, dt)
        new = p.xy.copy()
        if float(np.linalg.norm(new - old)) < 1e-9:
            return
        if not self._person_overlaps(p, new) or self._person_overlaps(p, old):
            return                       # 没碰上 / 本来就重叠（让它可以逃开）
        d = new - old
        r = float(getattr(p, "radius", PERSON_R))
        for ang in (np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2):
            c, s = float(np.cos(ang)), float(np.sin(ang))
            cand = old + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
            if self._person_overlaps(p, cand):
                continue
            if not self.scene.is_free(cand, margin=r * 0.75):
                continue
            p.xy = cand
            p.vel = (cand - old) / max(dt, 1e-6)
            return
        # 侧向让行也不通（间距只差一点点、单步位移小于需要让开的量）
        # → 在 16 个方向里挑「离最近的人/车最远」的一步，沿离开方向滑出去。
        # 这样既不穿模（间距单调变大），也不会永久卡死（站在原地等）。
        base_clear = self._min_clearance(p, old)
        best, best_clear = None, base_clear
        step = float(np.linalg.norm(d))
        for ang in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
            c, s = float(np.cos(ang)), float(np.sin(ang))
            cand = old + np.array([c * step, s * step]) if step > 1e-9 else old
            if not self.scene.is_free(cand, margin=r * 0.75):
                continue
            clear = self._min_clearance(p, cand)
            if clear > best_clear + 1e-9:
                best_clear, best = clear, cand
        if best is not None:
            p.xy = best
            p.vel = (best - old) / max(dt, 1e-6)
            return
        p.xy = old
        p.vel = np.zeros(2, dtype=np.float64)

    def _min_clearance(self, p, xy):
        """`xy` 到「其他人（含机器人）」的最小间距，用于脱困时挑方向。"""
        best = 1e9
        r = float(getattr(p, "radius", PERSON_R))
        for q in self._people():
            if q is p:
                continue
            rq = float(getattr(q, "radius", PERSON_R))
            best = min(best, float(np.linalg.norm(np.asarray(xy, float) - q.xy))
                       - (r + rq + 0.04))
        best = min(best, float(np.linalg.norm(np.asarray(xy, float) - self.pose[:2]))
                   - (r + ROBOT_RADIUS + 0.05))
        return best

    def _step_ped(self, p, dt):
        """干扰行人：交叉/人群缓慢穿行；不撞进障碍（碰墙则反向）。"""
        if getattr(p, "_wander", False):
            # 简单随机直线走，碰障碍就换方向
            dirv = getattr(p, "dirvec", np.array([1.0, 0.0]))
            nx = p.xy + dirv * p.speed * dt
            if self.scene.is_free(nx, margin=p.radius + 0.08) and \
                    is_free_dyn(self.scene, nx, [q for q in self.peds if q is not p],
                                p.radius * 0.8):
                p.xy = nx
                p.heading = float(np.arctan2(dirv[1], dirv[0]))
            else:
                p.dirvec = -dirv
                p.heading = float(np.arctan2(-dirv[1], -dirv[0]))
        elif p.speed > 0.0:
            p.step(dt)

    # ------------------------------------------------------------ 汇总指标
    def metrics(self):
        L = self.obs_log
        if not L:
            return {}
        def _m(k):
            return float(np.mean([r[k] for r in L]))
        vis = np.array([r["visible"] for r in L], dtype=bool)
        idx_vis = np.where(vis)[0]
        # 丢失/恢复（连续不可见 ≥ 0.5 s，同 E11 口径）
        want_n = int(np.ceil(0.5 / self.cfg["dt"]))
        losses, rec, cur = [], [], 0
        for v_ in vis:
            if not v_:
                cur += 1
            else:
                if cur >= want_n:
                    losses.append(cur)
                    rec.append(cur)
                cur = 0
        if cur >= want_n:
            losses.append(cur)
        # 可播片段：连续 ≥5 s 满足构图 + 正面 + 在带内
        run_ok, run_len = 0, 0
        for r in L:
            good = bool(r["composition_ok"] and r["front_ok"] and r["in_band"])
            if good:
                run_len += 1
                if run_len >= int(round(5.0 / self.cfg["dt"])):
                    run_ok += 1
            else:
                run_len = 0
        n_vis = max(len(idx_vis), 1)
        raw_clip = sum(1 for r in L if r["visible"] and not r["raw_face_in"]) / n_vis
        del_clip = sum(1 for r in L if r["visible"] and not r["delivered_in"]) / n_vis
        sel_vals = [r["sel_ok"] for r in L if r["sel_ok"] >= 0]
        wrong_sel_rate = (float(sum(1 for v in sel_vals if v == 0) / len(sel_vals))
                          if sel_vals else 0.0)
        return {
            "TCR": _m("in_band") * _m("visible"),
            "FrontTCR": float(np.mean([(r["visible"] and r["front_ok"] and
                                        r["in_band"] and r["raw_face_in"])
                                       for r in L])),
            "front_rate": float(np.mean([(r["visible"] and r["front_ok"])
                                         for r in L])),
            "face_vis_rate": float(np.mean([(r["visible"] and r["raw_face_in"])
                                            for r in L])),
            "raw_face_clip_rate": float(raw_clip),
            "delivered_clip_rate": float(del_clip),
            "composition_pass_rate": _m("composition_ok"),
            "usable_clip_rate": float(run_ok / max(len(L), 1)),
            "view_pitch_err_deg": float(np.mean(
                [r["pitch_err"] for r in L if r["visible"]])) if np.any(vis) else 0.0,
            "pitch_before_deg": float(np.mean(
                [r["elev_deg"] for r in L if r["visible"] and np.isfinite(r["elev_deg"])]))
                if np.any(vis) else 0.0,
            "pitch_after_deg": float(np.mean(
                [r["pitch_used"] for r in L if r["visible"]])) if np.any(vis) else 0.0,
            "face_center_err": _m("center_err"),
            "face_scale_err": _m("face_scale_err"),
            "valid_area_frac": _m("valid_frac"),
            "err_mean": float(np.mean([abs(r["dist"] - self.want_dist) for r in L])),
            "err_std": float(np.std([abs(r["dist"] - self.want_dist) for r in L])),
            "bearing_mean_deg": float(np.degrees(np.mean([abs(r["bearing"]) for r in L]))),
            "vis_rate": _m("visible"),
            "in_band_rate": _m("in_band"),
            "n_loss": len(losses),
            "rec_ms_median": float(np.median(rec) * self.cfg["dt"] * 1000) if rec else 0.0,
            "rec_ms_p90": float(np.percentile(rec, 90) * self.cfg["dt"] * 1000) if rec else 0.0,
            "steps": len(L), "n_collide": int(self.n_collide),
            "wrong_sel_rate": wrong_sel_rate,
            "sel_steps": len(sel_vals),
            "init_sel_correct": -1 if self._init_sel_correct is None
            else int(bool(self._init_sel_correct)),
        }


def raycast_vlog(scene, origin, angles, dyn_peds=(), max_range=LIDAR_MAX_RANGE):
    """真值可见性用 2D 射线（含家具 + 动态行人；与激光一致）。"""
    from .sensors import raycast
    grid = occ_with_peds(scene, list(dyn_peds)) if dyn_peds else scene.occ
    return raycast(scene, origin, angles, max_range=max_range, grid=grid,
                   max_steps=300)


def _virtual_valid_frac(yaw_deg, pitch_deg, zoom, W, H, hfov_deg, nx=9, ny=7):
    """虚拟输出画面中落在原始 FOV 内的像素占比（粗网格解析采样）。"""
    r_c, u_c, f_c = camera_axes(yaw_deg, pitch_deg)
    f_v, cxo, cyo = intrinsics(W, H, hfov_deg, zoom)
    f_r, cxr, cyr = intrinsics(W, H, hfov_deg, 1.0)
    us = np.linspace(0, W - 1, nx)
    vs = np.linspace(0, H - 1, ny)
    uu, vv = np.meshgrid(us, vs)
    dx = (uu - cxo) / f_v
    dy = (cyo - vv) / f_v
    dirs = dx[..., None] * r_c + dy[..., None] * u_c + f_c
    z = dirs[..., 2]
    zz = np.where(z > 1e-6, z, 1.0)
    ur = cxr + f_r * dirs[..., 0] / zz
    vr = cyr - f_r * dirs[..., 1] / zz
    ok = (z > 1e-6) & (ur >= 0) & (ur <= W - 1) & (vr >= 0) & (vr <= H - 1)
    return float(ok.mean())


# ================================================================ 策略族
class VlogPolicy:
    """正面 Vlog 跟拍策略（可用开关构造基线/消融/上界臂）。

    use_front  : 是否执行「人前取位 + 倒退跟拍」（D1）
    use_view   : 是否执行电子平视/构图虚拟相机（D3）
    use_reid   : 是否做外观+时空记忆选人（D2）
    oracle     : 真值上界臂（显式标注；其余臂不得读真值）
    """

    def __init__(self, use_front=True, use_view=False, use_reid=True,
                 oracle=False, selection_mode="full", use_appearance=None,
                 use_memory=None, use_motion=None, use_hysteresis=None,
                 gate_lost_s=0.40, head_flip_k=0, vel_smooth=0.0,
                 front_anchor="velocity", cue_k=3, cue_tol_deg=35.0,
                 cue_gain=0.15,
                 k_ang=1.9, k_v=1.0, search_w=0.9,
                 v_frac=0.95, rear_safe=0.58):
        self.use_front = bool(use_front)
        self.use_view = bool(use_view)
        self.use_reid = bool(use_reid) if use_appearance is None else bool(use_appearance)
        self.oracle = bool(oracle)
        self.selection_mode = selection_mode
        self.use_memory = True if use_memory is None else bool(use_memory)
        self.use_motion = True if use_motion is None else bool(use_motion)
        self.use_hysteresis = True if use_hysteresis is None else bool(use_hysteresis)
        self.gate_lost_s = float(gate_lost_s)
        self.head_flip_k = int(head_flip_k)
        self.vel_smooth = float(vel_smooth)
        self.front_anchor = str(front_anchor)
        self.cue_k = int(cue_k)
        self.cue_tol_deg = float(cue_tol_deg)
        self.cue_gain = float(cue_gain)
        self.k_ang = float(k_ang)
        self.k_v = float(k_v)
        self.search_w = float(search_w)
        self.v_frac = float(v_frac)
        self.rear_safe = float(rear_safe)
        self.tracker = None
        self.instruction = None
        self._last_bearing = 0.0
        self._last_view = (0.0, 0.0, 1.0)
        self._last_sel_xy = None
        self.stats = {}
        self.view_cmd = (0.0, 0.0, 1.0)
        self._dist_ema = None
        self._vff_ema = 0.0
        self._t = 0.0
        self._reloc_active = False
        self._reloc_goal = None
        self._reloc_t0 = 0.0
        self._reloc_txy = None
        self._last_txy = None

    # ------------------------------------------------------------ 生命周期
    def reset(self, env):
        self.v_max = float(env.cfg["v_max"]) * self.v_frac
        self.w_max = float(env.cfg["w_max"])
        self.dt = float(env.cfg["dt"])
        self.instruction = getattr(env, "instruction", None)
        self._last_bearing = 0.0
        self._last_view = (0.0, 0.0, 1.0)
        self._last_sel_xy = None
        self.view_cmd = (0.0, 0.0, 1.0)
        self._dist_ema = None
        self._vff_ema = 0.0
        self._t = 0.0
        self._reloc_active = False
        self._reloc_goal = None
        self._reloc_t0 = 0.0
        self._reloc_txy = None
        self._last_txy = None
        self._in_front_mode = False
        self._heading_est = None
        self._flip_cand = None
        self._flip_n = 0
        self._vel_ema = None
        self._anchor = None
        self._cue_cand = None
        self._cue_n = 0
        self._last_seen_t = -1e9
        self._low_back_n = 0
        self._nav_rot = False
        self._nav_rot_t = 0.0
        self.stats = {"switches": 0, "wrong_sel_steps": 0, "sel_steps": 0}
        if not self.oracle:
            tkw = {}
            if self.selection_mode == "gated":
                tkw["gate_lost_s"] = self.gate_lost_s
            self.tracker = make_target_tracker(
                mode=self.selection_mode,
                instruction=self.instruction or "", dt=self.dt,
                use_appearance=self.use_reid, use_memory=self.use_memory,
                use_motion=self.use_motion, use_hysteresis=self.use_hysteresis,
                **tkw)

    @staticmethod
    def _obs_pose(obs):
        s = np.asarray(obs["state"], dtype=np.float64)
        return s[:2].copy(), float(s[2])

    # ------------------------------------------------------------ 选目标
    def _oracle_sel(self, obs, env):
        t = env.target
        rel = np.asarray(t.xy, float) - env.pose[:2]
        d = float(np.hypot(*rel))
        bearing = float(_wrap(np.arctan2(rel[1], rel[0]) - env.pose[2]))
        # 真值朝向/速度
        heading = float(t.heading)
        vel = np.asarray(t.vel, dtype=np.float64)
        return {
            "xy": np.asarray(t.xy, float).copy(),
            "bearing": bearing, "dist": d, "seen": True,
            "front": "front" if env.face_geometry()["front_ok"] else "side",
            "heading": heading, "vel": vel,
            "appearance": dict(t.appearance),
            "face_px": (env.face_geometry()["u_face"], env.face_geometry()["v_face"],
                        env.face_geometry()["head_px_h"]),
        }

    def _perceived_sel(self, obs, dets, env=None):
        pose_xy, th = self._obs_pose(obs)
        dets_to_world(dets, pose_xy, th)
        sel = self.tracker.update(dets, pose_xy, th, self.dt) if self.tracker else None
        if sel is None:
            return None
        det = sel["det"]
        xy = sel["xy"]
        vel = sel["vel"]
        heading = None
        a_robot = float(np.arctan2(pose_xy[1] - xy[1], pose_xy[0] - xy[0]))
        vnorm = float(np.linalg.norm(vel))
        # 带家具布局的网页演示（layout_mode）：目标站定面向镜头时，160×120
        # 画面上轨迹速度估计的零点噪声会短暂越过 0.05 m/s（实测 0.051）并
        # 翻成相反方向 → 机器人误判「目标背对」并重取机位、冲向目标。
        # 这里把「运动目标」的速度门槛提到 0.10 m/s（演示行走 0.16 m/s），
        # 并把「低 back 翻转」门槛提到 40 帧；正式评测分支阈值不变。
        layout = bool(getattr(env, "layout_mode", False))
        vel_use = vel
        if self.vel_smooth > 0.0:
            # 速度向量指数平滑（E30 探索臂）：抑制卡尔曼速度方向逐帧抖动
            if self._vel_ema is None:
                self._vel_ema = np.asarray(vel, float).copy()
            else:
                a_s = float(self.vel_smooth)
                self._vel_ema = a_s * self._vel_ema + (1.0 - a_s) * np.asarray(vel, float)
            vel_use = self._vel_ema
            vnorm = float(np.linalg.norm(vel_use))
        if vnorm > (0.10 if layout else 0.05):
            # 运动目标：用强低通轨迹回归的世界速度方向（稳定、抗量化抖动）
            cand = float(np.arctan2(vel_use[1], vel_use[0]))
            if self.head_flip_k > 0 and self._heading_est is not None:
                # E29 方向确认迟滞：>60° 的朝向突变需连续 K 帧自洽才接受
                d_flip = abs(_wrap(cand - float(self._heading_est)))
                if d_flip <= np.deg2rad(60.0):
                    heading = cand
                    self._heading_est = heading
                    self._flip_cand = None
                    self._flip_n = 0
                else:
                    if (self._flip_cand is not None and
                            abs(_wrap(cand - float(self._flip_cand))) <= np.deg2rad(45.0)):
                        self._flip_n += 1
                    else:
                        self._flip_cand = cand
                        self._flip_n = 1
                    if self._flip_n >= self.head_flip_k:
                        heading = cand
                        self._heading_est = heading
                        self._flip_cand = None
                        self._flip_n = 0
                    else:
                        heading = float(self._heading_est)
                        self.stats["head_flips_suppressed"] = \
                            int(self.stats.get("head_flips_suppressed", 0)) + 1
            else:
                heading = cand
                self._heading_est = heading
            self._low_back_n = 0
        elif det is not None and det.front == "back":
            # 低速/静止且多次看到背面（停步掉头）→ 新朝向背对机器人（防抖）
            self._low_back_n = min(self._low_back_n + 1, 40)
            if self._low_back_n >= (40 if layout else 4):
                heading = _wrap(a_robot + np.pi)
                self._heading_est = heading
            elif self._heading_est is not None:
                heading = float(self._heading_est)
            else:
                heading = _wrap(a_robot + np.pi)
                self._heading_est = heading
        elif self._heading_est is not None:
            # 速度暂不可靠：保持上次稳定朝向（避免「正面=朝机器人」自洽漂移）
            heading = float(self._heading_est)
            self._low_back_n = max(0, self._low_back_n - 1)
        else:
            # 首帧/从未有过稳定速度：任务约定目标初始面向机器人
            heading = a_robot
            self._heading_est = heading
        if det is not None:
            bearing = det.bearing
            dist = det.dist
            W, H = obs["image"].shape[1], obs["image"].shape[0]
            c0, r0, c1, r1 = det.bbox
            bh = max(1, r1 - r0)
            u_face = 0.5 * (c0 + c1 - 1)
            v_face = r0 + 0.105 * bh
            face_h_px = 0.17 * bh
        else:
            # 丢失时用记忆位置换算回观测方位
            rel = xy - pose_xy
            dist = float(np.hypot(*rel))
            bearing = float(_wrap(np.arctan2(rel[1], rel[0]) - th))
            u_face = v_face = None
            face_h_px = None
        return {
            "xy": xy, "bearing": bearing, "dist": dist, "seen": det is not None,
            "front": det.front if det is not None else "side",
            "side_sign": float(det.side_sign) if det is not None else 0.0,
            "heading": heading, "vel": vel,
            "appearance": {"upper": sel["upper"], "lower": sel["lower"]},
            "face_px": None if u_face is None else (u_face, v_face, face_h_px),
            "track_id": sel["track_id"], "lost_for": sel["lost_for"],
        }

    # ------------------------------------------------------------ 安全/控制
    @staticmethod
    def _rear_clear(obs, half_deg=32.0, n=120):
        lid = np.asarray(obs["lidar"], dtype=float)
        if lid.size == 0:
            return 9.0
        ang = np.linspace(-np.pi, np.pi, lid.size, endpoint=False)
        # 机器人后方对应 ±(pi - half)
        rear = lid[np.abs(np.abs(ang) - np.pi) <= np.deg2rad(half_deg)]
        return float(rear.min()) if rear.size else 9.0

    @staticmethod
    def _rear_steer_bias(obs, half_deg=38.0):
        """后方净空不足时朝较空的斜后方转（±w 偏置），避免一直顶着障碍。"""
        lid = np.asarray(obs["lidar"], dtype=float)
        if lid.size == 0:
            return 0.0
        ang = np.linspace(-np.pi, np.pi, lid.size, endpoint=False)
        # 左后 / 右后扇区（角度相对车头：正=左）
        left = lid[(ang > np.pi / 2) & (ang < np.pi)]
        right = lid[(ang < -np.pi / 2) & (ang > -np.pi)]
        if left.size == 0 or right.size == 0:
            return 0.0
        cl, cr = float(left.min()), float(right.min())
        if abs(cl - cr) < 0.08:
            return 0.0
        # 左后空 → 车头向左转（让车尾摆向右/远离后方障碍？选经验方向：朝空侧转）
        return 0.35 if cl > cr else -0.35

    def _front_clear_n(self, obs, half_deg=22.0):
        lid = np.asarray(obs["lidar"], dtype=float)
        if lid.size == 0:
            return 9.0
        ang = np.linspace(-np.pi, np.pi, lid.size, endpoint=False)
        fr = lid[np.abs(ang) <= np.deg2rad(half_deg)]
        return float(fr.min()) if fr.size else 9.0

    def _nav_to(self, obs, env, goal, pose_xy, th, txy=None):
        """导航到世界目标点（人前机位点 / 记忆点），避开障碍与近处目标本体。"""
        goal = np.asarray(goal, dtype=float)
        gv = goal - pose_xy
        gd = float(np.hypot(*gv))
        # 旋转对准模式（带迟滞）：一旦进入就转到朝向记忆目标/对准，避免在
        # 「gd 刚过阈值→移动→又过阈值」之间来回摆动
        if self._nav_rot:
            if self._t - self._nav_rot_t > 2.5:
                self._nav_rot = False
            else:
                if txy is None:
                    self._nav_rot = False
                else:
                    b = float(_wrap(np.arctan2(txy[1] - pose_xy[1],
                                               txy[0] - pose_xy[0]) - th))
                    if abs(b) < 0.12:
                        self._nav_rot = False
                        return 0.0, 0.0
                    w = float(np.clip(self.k_ang * 1.1 * b, -self.w_max, self.w_max))
                    return 0.0, w
        if gd < 0.38:
            # 接近机位点：停下平移，优先转向记忆中的目标
            if txy is not None:
                self._nav_rot = True
                self._nav_rot_t = self._t
                b = float(_wrap(np.arctan2(txy[1] - pose_xy[1],
                                           txy[0] - pose_xy[0]) - th))
                w = float(np.clip(self.k_ang * 1.1 * b, -self.w_max, self.w_max))
                return 0.0, w
            return 0.0, 0.0
        # 近处目标本体绕行（目标不在激光里，需显式绕行；不可从目标身上穿过）
        block_t = False
        if txy is not None:
            to_t = np.asarray(txy, float) - pose_xy
            dtg = float(np.hypot(*to_t))
            goal_vec = goal - pose_xy
            fwd_u = np.array([np.cos(th), np.sin(th)])
            # 目标挡在「当前位置→机位点」的通道上：先去侧向过点，绕过目标本体
            if dtg < 1.25 and float(np.dot(to_t, goal_vec)) > 0.0:
                perp = np.array([-to_t[1], to_t[0]]) / max(dtg, 1e-6)
                side = 1.0 if float(np.dot(goal_vec, perp)) >= 0 else -1.0
                # 优先选择有空间的绕行侧
                for sgn in (side, -side):
                    pass_pt = np.asarray(txy, float) + sgn * 1.0 * perp
                    if env.scene.is_free(pass_pt, margin=0.25):
                        side = sgn
                        break
                pass_pt = np.asarray(txy, float) + side * 1.0 * perp
                gv = pass_pt - pose_xy
                gd = float(np.hypot(*gv))
                if float(np.dot(to_t, fwd_u)) > 0.93 * dtg and dtg < 0.58:
                    block_t = True
        bg = float(_wrap(np.arctan2(gv[1], gv[0]) - th))
        bg_av = steer_with_avoidance(obs, env, bg, safe=0.65)
        w = float(np.clip(self.k_ang * 0.95 * bg_av, -self.w_max, self.w_max))
        if abs(bg_av) > np.deg2rad(72) or block_t:
            v = 0.0
        else:
            v = float(np.clip(self.k_v * 0.95 * gd, 0.0, self.v_max * 0.95))
            v *= float(np.clip(1.0 - abs(bg_av) / np.deg2rad(110), 0.30, 1.0))
        return v, w

    def _update_anchor(self, sel, pose_xy, tx, ty):
        """E30 观测驱动机位锚点角：只用正/侧/背类别与 side_sign 更新，不读速度。"""
        a_robot = float(np.arctan2(pose_xy[1] - ty, pose_xy[0] - tx))
        if self._anchor is None:
            # 首帧：任务约定目标初始面向机器人（与既有臂首帧回退一致）
            self._anchor = a_robot
        if not sel.get("seen", False):
            return float(self._anchor)
        fr = sel.get("front", "side")
        if fr == "front":
            phi = a_robot
        elif fr == "back":
            phi = _wrap(a_robot + np.pi)
        else:
            ss = float(sel.get("side_sign", 0.0))
            if abs(ss) < 0.5:
                # 方向模糊（近正面/侧面无符号）：保持锚点
                self._cue_cand = None
                self._cue_n = 0
                return float(self._anchor)
            # 几何标定：δ=−90°（θ_t=a_robot−π/2）时 side_sign=+1，反之 −1
            phi = _wrap(a_robot - (np.pi / 2.0) * (1.0 if ss > 0 else -1.0))
        d = _wrap(phi - float(self._anchor))
        tol = np.deg2rad(self.cue_tol_deg)
        if abs(d) <= tol:
            self._anchor = _wrap(float(self._anchor) + self.cue_gain * d)
            self._cue_cand = None
            self._cue_n = 0
            self.stats["cue_updates"] = int(self.stats.get("cue_updates", 0)) + 1
        else:
            if (self._cue_cand is not None and
                    abs(_wrap(phi - float(self._cue_cand))) <= tol):
                self._cue_n += 1
            else:
                self._cue_cand = phi
                self._cue_n = 1
            if self._cue_n >= self.cue_k:
                self._anchor = phi
                self._cue_cand = None
                self._cue_n = 0
                self.stats["cue_jumps"] = int(self.stats.get("cue_jumps", 0)) + 1
        return float(self._anchor)

    def _front_mode(self, obs, sel, env):
        """人前取位 + 倒退跟拍控制。"""
        pose_xy, th = self._obs_pose(obs)
        tx, ty = float(sel["xy"][0]), float(sel["xy"][1])
        bearing = float(sel["bearing"])
        dist = float(sel["dist"])
        if self.front_anchor == "cue":
            heading = self._update_anchor(sel, pose_xy, tx, ty)
        else:
            heading = float(sel["heading"])
        # 期望距离：按目标朝向定义的机位点 P_front = target + want * [cos, sin](heading)
        want = getattr(env, "want_dist", VLOG_WANT)
        if hasattr(env, "safe_front_point"):
            p_front = env.safe_front_point(tx, ty, heading, want)
        else:
            p_front = np.array([tx + want * np.cos(heading),
                                ty + want * np.sin(heading)])
        delta = p_front - pose_xy
        d_front = float(np.hypot(*delta))
        # 已到机位点附近：用迟滞避免「转一点→又去追移动目标」的极限环
        in_pos = bool(d_front < (2.4 if self._in_front_mode else 1.20))
        if in_pos:
            self._in_front_mode = True
            self._reloc_active = False
            self.stats["mode"] = "front"
            # 面向目标；距离误差为正=靠近（v>0），为负=后退（v<0）
            # 大方位误差时先原地转向对准（避免边走边转导致目标甩出视野）
            if abs(bearing) > np.deg2rad(55):
                w = float(np.clip(self.k_ang * bearing, -self.w_max, self.w_max))
                return 0.0, w
            d_av = steer_with_avoidance(obs, env, bearing)
            slow = 1.0 if abs(d_av - bearing) < np.deg2rad(20) else 0.45
            w = float(np.clip(self.k_ang * d_av, -self.w_max, self.w_max))
            # 距离/目标速度做 EMA 平滑，抑制 160×120 下单目测距 1 px 量化抖动
            dist_s = dist if self._dist_ema is None else (
                0.65 * self._dist_ema + 0.35 * dist)
            self._dist_ema = dist_s
            # 前馈通道关闭（测速噪声 > 目标速度量级）；主靠距离 P 反馈，droop 仍在带内
            v_des = float(np.clip(self.k_v * (dist_s - want),
                                  -self.v_max, self.v_max))
            if v_des < 0:
                _layout = bool(getattr(env, "layout_mode", False))
                rear = self._rear_clear(obs, half_deg=(16.0 if _layout else 32.0))
                _safe = (0.30 if _layout else self.rear_safe)
                if rear < _safe:
                    if _layout:
                        # 有家具布局的网页演示：后方被挡就原地保持，避免持续顶墙计碰撞
                        v_des = 0.0
                    else:
                        # 后方有障碍：限制倒退，并朝后方较空的一侧微转，绕开后继续退行
                        v_des = min(v_des * 0.20, 0.0)
                        w += self._rear_steer_bias(obs)
                elif abs(bearing) > np.deg2rad(35):
                    # 倒退时若目标不在正前，不高速后退（安全）
                    v_des *= 0.45
            else:
                v_des *= slow
            return float(v_des), float(w)
        # 重新取位：朝人前机位点走（避开障碍与目标本体）
        self.stats["mode"] = "relocate"
        self._in_front_mode = False
        self._reloc_active = True
        self._reloc_goal = p_front.copy()
        self._reloc_t0 = self._t
        self._reloc_txy = np.asarray(sel["xy"], dtype=float).copy()
        return self._nav_to(obs, env, p_front, pose_xy, th,
                            self._reloc_txy)

    def _rear_mode(self, obs, sel, env):
        """后随/反应式基线（同一 Vlog 感知口径，不做人前取位/视角纠正）。"""
        self.stats["mode"] = "rear"
        if not sel.get("seen", False):
            return self._lost_ctrl(obs, sel, env)
        bearing = float(sel["bearing"])
        dist = float(sel["dist"])
        want = getattr(env, "want_dist", VLOG_WANT)
        hd = steer_with_avoidance(obs, env, bearing)
        slow = 1.0 if abs(hd - bearing) < np.deg2rad(20) else 0.45
        w = float(np.clip(self.k_ang * hd, -self.w_max, self.w_max))
        v = float(np.clip(self.k_v * (dist - want),
                          -self.v_max * 0.6, self.v_max))
        if v < 0:
            if self._rear_clear(obs) < self.rear_safe:
                v = min(v * 0.25, 0.0)
        return float(v * slow), float(w)

    def _lost_ctrl(self, obs, sel, env):
        self.stats["mode"] = "lost"
        if sel is not None and sel.get("lost_for", 99) < 1.5:
            # 记忆：朝最后方位转向（若在动则还能预测）
            b = float(sel.get("bearing", self._last_bearing))
            w = float(np.clip(self.k_ang * 0.8 * b, -self.w_max, self.w_max))
            return 0.0, w
        return 0.0, float(self.search_w * 1.25)

    def _view_ctrl(self, obs, sel, env):
        """D3：由目标脸部像素求虚拟相机俯仰/偏航/变焦（纯旋转单应）。"""
        if not self.use_view:
            return (0.0, 0.0, 1.0)
        W, H = obs["image"].shape[1], obs["image"].shape[0]
        if sel is None or not sel.get("seen", False) or sel.get("face_px") is None:
            return self._last_view
        u, v, face_h = sel["face_px"]
        if not (np.isfinite(u) and np.isfinite(v)):
            return self._last_view
        d_raw = pixel_to_dir(u, v, W, H, CAMERA_HFOV_DEG)
        desired_h = 0.18 * H
        if face_h and face_h > 1.0:
            zoom = float(np.clip(desired_h / face_h, 1.0, 2.6))
            # 允许在构图尺度容差内略增变焦：虚拟 FOV 收窄可提升「完全落在原始 FOV 内」比例
            zoom_max = float(np.clip(0.245 * H / face_h, 1.0, 2.6))
        else:
            zoom = 1.0
            zoom_max = 1.0
        tu, tv = VLOG_VIEW_UV[0] * W, VLOG_VIEW_UV[1] * H
        yaw, pitch = solve_view_for_target(d_raw, tu, tv, W, H,
                                           CAMERA_HFOV_DEG, zoom=zoom)
        for _ in range(5):
            vf = _virtual_valid_frac(yaw, pitch, zoom, W, H, CAMERA_HFOV_DEG)
            if vf >= 0.93 or zoom >= zoom_max - 1e-3:
                break
            zoom = min(zoom_max, zoom * 1.06)
            yaw, pitch = solve_view_for_target(d_raw, tu, tv, W, H,
                                               CAMERA_HFOV_DEG, zoom=zoom)
        # 限幅（电子云台合理范围）
        yaw = float(np.clip(yaw, -55.0, 55.0))
        pitch = float(np.clip(pitch, -35.0, 55.0))
        self._last_view = (yaw, pitch, zoom)
        return self._last_view

    @staticmethod
    def _target_h_clip_note(sel, env):
        return None

    # ------------------------------------------------------------ 主循环
    def act(self, obs, env):
        if self.tracker is None and not self.oracle and self.instruction is None:
            self.instruction = obs.get("instruction", "")
        if self.tracker is not None and self.tracker.want is None:
            self.tracker.want = parse_instruction(self.instruction or "")
        if self.oracle:
            sel = self._oracle_sel(obs, env)
            dets = None
        else:
            dets = detect_persons(obs["image"], CAMERA_HFOV_DEG, CAMERA_HEIGHT)
            sel = self._perceived_sel(obs, dets, env)
        # 供环境评估选人是否正确 & 供指标（只在本帧真正检出选中目标时上报，
        # 丢失期间的记忆预测不算「锁错人」）
        if sel is not None and (self.oracle or sel.get("seen", False)):
            env._policy_sel_xy = np.asarray(sel["xy"], dtype=float).copy()
            self._last_sel_xy = sel["xy"].copy()
            self.stats["sel_steps"] += 1
        else:
            env._policy_sel_xy = None
        if sel is not None and sel.get("seen", False):
            self._last_bearing = float(sel["bearing"])
        # 控制
        self._t += float(self.dt)
        if sel is not None and sel.get("seen", False):
            self._last_txy = np.asarray(sel["xy"], dtype=float).copy()
            self._last_seen_t = self._t
        if self.use_front:
            if sel is not None and sel.get("seen", False):
                v, w = self._front_mode(obs, sel, env)
            elif (not self.oracle and self._reloc_active and
                  self._reloc_goal is not None and
                  (self._t - self._reloc_t0) < 45.0):
                # 取位途中目标暂时离开视野：先用跟踪器记忆/预测更新机位点；
                # 但记忆朝向在拐角后会过期 —— 每约 1.2 s 停下原地转向记忆目标
                # 重新捕获（see-then-move），刷新朝向后再继续取位。
                self.stats["mode"] = "relocate_mem"
                pose_xy, th = self._obs_pose(obs)
                # 冻结丢失瞬间的机位点/目标位置（不使用会过期的速度外推），
                # 到达后原地转向记忆目标重新捕获并刷新
                v, w = self._nav_to(obs, env, self._reloc_goal,
                                    pose_xy, th, self._reloc_txy)
            elif sel is not None and (self.oracle or
                                      sel.get("lost_for", 99) < 1.0):
                v, w = self._front_mode(obs, sel, env)
            else:
                if sel is not None and sel.get("lost_for", 99) >= 3.0:
                    self._reloc_active = False
                v, w = self._lost_ctrl(obs, None, env)
        else:
            if sel is None:
                v, w = self._lost_ctrl(obs, None, env)
            elif not sel.get("seen", False) and not self.oracle and \
                    sel.get("lost_for", 99) >= 2.5:
                v, w = self._lost_ctrl(obs, None, env)
            else:
                v, w = self._rear_mode(obs, sel, env)
        # 视图命令
        self.view_cmd = self._view_ctrl(obs, sel, env)
        env._view_cmd = self.view_cmd
        # 安全限幅
        v = float(np.clip(v, -self.v_max, self.v_max))
        w = float(np.clip(w, -self.w_max, self.w_max))
        # 统计
        if sel is not None and not sel.get("seen", False):
            pass
        return np.array([v, w], dtype=np.float64)

    def get_stats(self):
        st = dict(self.stats)
        if self.tracker is not None:
            st["switches"] = int(self.tracker.switch_count)
        return st


class VlogPolicyOracle(VlogPolicy):
    """真值上界臂：用真值目标位置/朝向/完美脸部几何。"""
    def __init__(self, **kw):
        kw["oracle"] = True
        kw.setdefault("use_front", True)
        kw.setdefault("use_view", True)
        kw.setdefault("use_reid", True)
        super().__init__(**kw)

    def reset(self, env):
        super().reset(env)
        # oracle 的 view_ctrl 用真值脸部几何；在 act 中覆盖
    def _view_ctrl(self, obs, sel, env):
        if not self.use_view:
            return (0.0, 0.0, 1.0)
        g = env.face_geometry()
        W, H = obs["image"].shape[1], obs["image"].shape[0]
        if not (np.isfinite(g["u_face"]) and np.isfinite(g["v_face"])):
            return self._last_view
        d_raw = g["d_raw"]
        desired_h = 0.18 * H
        face_h = max(g["head_px_h"], 1e-3)
        zoom = float(np.clip(desired_h / face_h, 1.0, 2.6))
        zoom_max = float(np.clip(0.245 * H / face_h, 1.0, 2.6))
        tu, tv = VLOG_VIEW_UV[0] * W, VLOG_VIEW_UV[1] * H
        yaw, pitch = solve_view_for_target(d_raw, tu, tv, W, H,
                                           CAMERA_HFOV_DEG, zoom=zoom)
        for _ in range(5):
            vf = _virtual_valid_frac(yaw, pitch, zoom, W, H, CAMERA_HFOV_DEG)
            if vf >= 0.93 or zoom >= zoom_max - 1e-3:
                break
            zoom = min(zoom_max, zoom * 1.06)
            yaw, pitch = solve_view_for_target(d_raw, tu, tv, W, H,
                                               CAMERA_HFOV_DEG, zoom=zoom)
        yaw = float(np.clip(yaw, -55.0, 55.0))
        pitch = float(np.clip(pitch, -35.0, 55.0))
        self._last_view = (yaw, pitch, zoom)
        return self._last_view


# 具名策略族（web_sim / 脚本共用）
def make_vlog_policy(name):
    if name == "vlog_rear":
        return VlogPolicy(use_front=False, use_view=False,
                          selection_mode="full")
    if name == "vlog_front":
        return VlogPolicy(use_front=True, use_view=False,
                          selection_mode="full")
    if name == "vlog_front_view":
        return VlogPolicy(use_front=True, use_view=True,
                          selection_mode="full")
    if name == "vlog_full":
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="full")
    if name == "vlog_color_only":
        # 消融：无时空记忆/无外观匹配，只按当前帧指令颜色+最近距离
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="color_only", use_memory=False,
                          use_motion=False, use_hysteresis=False)
    if name == "vlog_nearest":
        # 消融：只看最近的人（不用属性/指令）
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="nearest", use_memory=False,
                          use_motion=False, use_hysteresis=False)
    if name == "vlog_sort":
        # 对比臂：SORT 式（卡尔曼 + IoU 匈牙利关联），选人只做一次性外观绑定
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="sort", use_memory=True,
                          use_motion=True, use_hysteresis=True)
    if name == "vlog_bytetrack":
        # 对比臂：ByteTrack 式（两阶段关联：先高置信、再低置信）
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="bytetrack", use_memory=True,
                          use_motion=True, use_hysteresis=True)
    if name == "vlog_kf_mem":
        # 对比臂：记忆槽换成匀速卡尔曼（其余与 vlog_full 完全相同）
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="kf_mem")
    if name == "vlog_bev_mem":
        # 对比臂：记忆换成 12×4 方向证据图（分布而非单点）
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="bev_mem")
    if name == "vlog_hybrid":
        # E27 组合臂：选人沿用 full，状态输出用卡尔曼（见 HybridMemTracker）
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="hybrid")
    if name == "vlog_gated":
        # E28 遮挡门控组合臂：lost_for ≥ 0.4 s 才切卡尔曼状态（预注册主门限）
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="gated")
    if name == "vlog_gated_02":
        # E28 敏感性：门限 τ = 0.2 s
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="gated", gate_lost_s=0.2)
    if name == "vlog_gated_08":
        # E28 敏感性：门限 τ = 0.8 s
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="gated", gate_lost_s=0.8)
    if name == "vlog_kfpos":
        # 探索臂（E29 候选）：只替换位置通道（KfPosTracker），速度仍用 full 回归
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="kf_pos")
    if name == "vlog_vgate":
        # 探索臂（E29 候选）：滑窗可见率门控遮挡态，遮挡态才切卡尔曼状态
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="vgate")
    if name == "vlog_hybrid_h":
        # E29 主臂：hybrid + 朝向速度方向确认迟滞（K=10 帧）
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="hybrid", head_flip_k=10)
    if name == "vlog_hybrid_h06":
        # E29 敏感性：K=6 帧
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="hybrid", head_flip_k=6)
    if name == "vlog_hybrid_h15":
        # E29 敏感性：K=15 帧
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="hybrid", head_flip_k=15)
    if name == "vlog_hybrid_s":
        # 探索臂（E30 候选）：hybrid + 速度向量指数平滑（0.8）
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="hybrid", vel_smooth=0.8)
    if name == "vlog_cue":
        # E30 主臂：选人/跟踪与 vlog_full 相同，机位点方向改用观测驱动锚点
        return VlogPolicy(use_front=True, use_view=True, use_reid=True,
                          selection_mode="full", front_anchor="cue")
    if name == "vlog_oracle":
        return VlogPolicyOracle()
    raise KeyError(f"unknown vlog policy: {name}")


VLOG_POLICIES = ("vlog_rear", "vlog_front", "vlog_front_view", "vlog_full",
                 "vlog_color_only", "vlog_nearest", "vlog_oracle",
                 "vlog_sort", "vlog_bytetrack", "vlog_kf_mem", "vlog_bev_mem",
                 "vlog_hybrid", "vlog_gated", "vlog_gated_02", "vlog_gated_08",
                 "vlog_kfpos", "vlog_vgate",
                 "vlog_hybrid_h", "vlog_hybrid_h06", "vlog_hybrid_h15",
                 "vlog_hybrid_s", "vlog_cue")


# ================================================================ 运行/评测
def run(policy_name="vlog_front", scenario="front_walk", episodes=20,
        seed_base=5000, stride=19, max_steps=600, want_dist=VLOG_WANT,
        verbose=True, seed=0, camera_augment=0.25):
    env = VlogEnv(seed=seed, scenario=scenario, want_dist=want_dist,
                  max_steps=max_steps, camera_augment=camera_augment)
    pol = make_vlog_policy(policy_name)
    rows, t0 = [], time.time()
    for ep in range(episodes):
        s = int(seed_base + ep * stride)
        obs = env.reset(seed=s)
        pol.reset(env)
        pol.v_max = float(env.cfg["v_max"]) * pol.v_frac
        pol.w_max = float(env.cfg["w_max"])
        while True:
            a = pol.act(obs, env)
            obs, _r, done, info = env.step(a)
            if done:
                break
        m = env.metrics()
        st = pol.get_stats() if hasattr(pol, "get_stats") else {}
        m.update({"seed": int(s), "policy": policy_name, "scenario": scenario,
                  "switches": int(st.get("switches", 0))})
        if verbose:
            print("  %-15s %-11s FrontTCR %5.1f%%  front %5.1f%%  构图 %5.1f%%  "
                  "仰角纠偏 %4.1f°  pitch(%.1f→%.1f)  coll %3d  sw %d (%.0fs)" % (
                      policy_name, scenario, 100 * m.get("FrontTCR", 0),
                      100 * m.get("front_rate", 0),
                      100 * m.get("composition_pass_rate", 0),
                      m.get("view_pitch_err_deg", 0),
                      m.get("pitch_before_deg", 0), m.get("pitch_after_deg", 0),
                      m.get("n_collide", 0), m.get("switches", 0),
                      time.time() - t0))
        rows.append(m)
    keys = ("FrontTCR", "front_rate", "face_vis_rate", "raw_face_clip_rate",
            "delivered_clip_rate", "composition_pass_rate", "usable_clip_rate",
            "view_pitch_err_deg", "pitch_before_deg", "pitch_after_deg",
            "face_center_err", "face_scale_err", "valid_area_frac", "TCR",
            "err_mean", "err_std", "bearing_mean_deg", "vis_rate",
            "in_band_rate", "n_loss", "rec_ms_median", "rec_ms_p90",
            "n_collide", "wrong_sel_rate", "switches")
    agg = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        if vals:
            agg[k] = float(np.mean(vals))
            agg[k + "_sd"] = float(np.std(vals))
    return {"agg": agg, "rows": rows,
            "config": {"policy": policy_name, "scenario": scenario,
                       "episodes": episodes, "seed_base": seed_base,
                       "stride": stride, "max_steps": max_steps,
                       "want_dist": want_dist, "band": list(env.band),
                       "target_speed": env.vlog_speed,
                       "camera_augment": camera_augment}}


def selftest(verbose=True):
    """端到端自测：渲染/检测/虚拟平视/策略冒烟/同种子确定性。"""
    from .vlog_perception import selftest as pselftest
    from .vlog_view import selftest as vselftest
    rv = vselftest(verbose=verbose)
    rp = pselftest(verbose=verbose)
    # 1 回合冒烟（front_walk）
    res1 = run("vlog_full", "front_walk", episodes=1, max_steps=40, verbose=verbose)
    res2 = run("vlog_full", "front_walk", episodes=1, max_steps=40, verbose=False)
    det = res1["rows"][0]["FrontTCR"] == res2["rows"][0]["FrontTCR"] and \
        res1["rows"][0]["n_collide"] == res2["rows"][0]["n_collide"]
    if verbose:
        print("[vlog selftest]", {"view": rv, "perception": rp,
                                  "deterministic": bool(det),
                                  "FrontTCR": res1["rows"][0]["FrontTCR"]})
    return {"view": rv, "perception": rp, "deterministic": bool(det),
            "FrontTCR": res1["rows"][0]["FrontTCR"]}


def main():
    ap = argparse.ArgumentParser(description="E22–E24 Vlog 正面跟拍（仿真）")
    ap.add_argument("--policies", default="vlog_rear,vlog_front,vlog_front_view,vlog_full,vlog_oracle")
    ap.add_argument("--scenarios", default="front_walk,front_turn,vlog_crowd,vlog_occl,vlog_narrow,vlog_light")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--want-dist", type=float, default=VLOG_WANT)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--stride", type=int, default=19)
    ap.add_argument("--camera-augment", type=float, default=0.25)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    print("=== Vlog 正面跟拍（仿真，%d 回合/格，期望距离 %.2f m，目标速度 %.2f m/s）==="
          % (a.episodes, a.want_dist, VLOG_TARGET_SPEED))
    out = {}
    for sc in a.scenarios.split(","):
        for p in a.policies.split(","):
            out[f"{p}|{sc}"] = run(
                p, sc, episodes=a.episodes, seed_base=a.seed_base,
                stride=a.stride, want_dist=a.want_dist, max_steps=a.max_steps,
                camera_augment=a.camera_augment)
    if a.out:
        d = os.path.dirname(a.out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\n已写入 {a.out}")


if __name__ == "__main__":
    main()
