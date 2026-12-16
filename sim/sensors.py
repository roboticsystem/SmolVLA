"""传感器仿真：2D 激光雷达 + 第一人称语义 RGB 相机。

对齐真机（不新增传感器）：
- 激光雷达：D6 级 —— 360° 扫描、最大 12 m、可配束数与角分辨率
- 相机：C70 级 —— 水平 FOV 64.5°，针孔模型

实现要点：
- 雷达用 **DDA（Amanatides-Woo）光线投射**，对全部射线向量化同步推进，无 Python 逐射线循环
- 相机背景只对**墙体**投射，家具/行人作为 **sprite** 按真实高度绘制并做逐列深度测试，
  因此近处物体会正确遮挡远处墙面
"""

from __future__ import annotations

import numpy as np

from .world import CELL, SEMANTICS

# 真机参数
LIDAR_MAX_RANGE = 12.0
CAMERA_HFOV_DEG = 64.5
CAMERA_HEIGHT = 0.35  # 相机离地高度（小车的相机大致高度）

# ---- Vlog 正面跟拍人物外观调色板（合成任务用，不涉及真实生物特征）----
# 上衣/下装颜色刻意用高饱和色，与场景家具的灰/暗色区分；检测器与渲染共用同一份。
VLOG_COLORS = {
    "red": (205, 45, 45),
    "blue": (40, 82, 205),
    "green": (45, 170, 70),
    "yellow": (230, 198, 45),
    "purple": (150, 62, 200),
    "cyan": (35, 190, 200),
}
VLOG_SKIN_RGB = (216, 170, 134)
VLOG_HAIR_RGB = (42, 34, 30)


def _raycast_rect(origin, angles, max_range, rect):
    """开阔矩形空房解析求交（与原 DDA 射线一致的返回值格式）。

    仅用于场景中只有矩形外墙、无家具/无动态占据的 Vlog 开阔测试床；
    其他场景（含 E11）不设置 `scene._raycast_rect`，仍走原 DDA。
    """
    fxmin, fxmax, fymin, fymax, c_min, c_max, r_min, r_max, H, W, xmin, ymin = rect
    ox, oy = float(origin[0]), float(origin[1])
    dx = np.cos(angles).astype(np.float64)
    dy = np.sin(angles).astype(np.float64)
    inf = np.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx > 1e-12, (fxmax - ox) / np.where(dx > 1e-12, dx, 1.0),
                      np.where(dx < -1e-12, (fxmin - ox) / np.where(dx < -1e-12, dx, -1.0), inf))
        ty = np.where(dy > 1e-12, (fymax - oy) / np.where(dy > 1e-12, dy, 1.0),
                      np.where(dy < -1e-12, (fymin - oy) / np.where(dy < -1e-12, dy, -1.0), inf))
    # 保证正距离（起点严格在自由区内）
    tx = np.where(tx > 1e-12, tx, inf)
    ty = np.where(ty > 1e-12, ty, inf)
    x_exit = tx <= ty
    t = np.minimum(tx, ty)
    hit = np.isfinite(t) & (t <= float(max_range))
    dist = np.where(hit, t, float(max_range))
    rows = np.full(len(dx), -1, dtype=np.int64)
    cols = np.full(len(dx), -1, dtype=np.int64)
    if hit.any():
        th = t[hit]
        xh = ox + th * dx[hit]
        yh = oy + th * dy[hit]
        xe = x_exit[hit]
        dxx = dx[hit]
        dyy = dy[hit]
        col_x = np.where(dxx > 0, c_max + 1, c_min - 1)
        row_y = np.where(dyy > 0, r_max + 1, r_min - 1)
        col = np.where(xe, col_x, np.floor((xh - xmin) / CELL).astype(np.int64))
        row = np.where(xe, np.floor((yh - ymin) / CELL).astype(np.int64), row_y)
        # 数值边界抖动：命中格必须落在墙体上（向外一格），并裁剪到场景栅格
        col = np.clip(col, 0, W - 1)
        row = np.clip(row, 0, H - 1)
        rows[hit] = row
        cols[hit] = col
    return dist, hit, rows, cols


def raycast(scene, origin, angles, max_range=LIDAR_MAX_RANGE, grid=None, max_steps=600):
    """对栅格做 2D 光线投射（DDA）。

    Args:
        scene: Scene
        origin: (2,) 世界坐标
        angles: (N,) 弧度
        grid: 布尔栅格；默认用 scene.occ（墙 + 物体）

    Returns:
        dist (N,)  命中距离（未命中为 max_range）
        hit  (N,)  是否命中
        rows, cols (N,) 命中格索引（未命中为 -1）
    """
    g = scene.occ if grid is None else grid
    rect = getattr(scene, "_raycast_rect", None)
    if rect is not None and (g is scene.occ or g is scene.wall_grid):
        return _raycast_rect(origin, angles, max_range, rect)
    H, W = g.shape
    xmin, _, ymin, _ = scene.bounds
    ox, oy = float(origin[0]), float(origin[1])

    dx = np.cos(angles).astype(np.float64)
    dy = np.sin(angles).astype(np.float64)
    N = angles.shape[0]

    gx = (ox - xmin) / CELL
    gy = (oy - ymin) / CELL
    # 必须是长度为 N 的数组：若写成标量，只有进入 DDA 循环后才会被 np.where 广播成数组，
    # 而「起点即在障碍内」的分支会在广播前索引标量而报错。
    ix = np.full(N, int(np.floor(gx)), dtype=np.int64)
    iy = np.full(N, int(np.floor(gy)), dtype=np.int64)

    stepx = np.where(dx > 0, 1, -1).astype(np.int64)
    stepy = np.where(dy > 0, 1, -1).astype(np.int64)

    inf = np.inf
    adx = np.abs(dx)
    ady = np.abs(dy)
    tdx = np.where(adx > 1e-12, CELL / np.where(adx > 1e-12, adx, 1.0), inf)
    tdy = np.where(ady > 1e-12, CELL / np.where(ady > 1e-12, ady, 1.0), inf)

    # 到第一条格边界的距离
    bxx = (np.floor(gx) + (stepx > 0)) * CELL + xmin
    byy = (np.floor(gy) + (stepy > 0)) * CELL + ymin
    tmx = np.where(adx > 1e-12, (bxx - ox) / np.where(adx > 1e-12, dx, 1.0), inf)
    tmy = np.where(ady > 1e-12, (byy - oy) / np.where(ady > 1e-12, dy, 1.0), inf)

    dist = np.full(N, float(max_range))
    hit = np.zeros(N, dtype=bool)
    rows = np.full(N, -1, dtype=np.int64)
    cols = np.full(N, -1, dtype=np.int64)
    done = np.zeros(N, dtype=bool)

    # 起点本身就在障碍内 → 距离 0
    inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    start_hit = np.zeros(N, dtype=bool)
    start_hit[inb] = g[iy[inb], ix[inb]]
    if start_hit.any():
        dist[start_hit] = 0.0
        hit[start_hit] = True
        rows[start_hit] = iy[start_hit]
        cols[start_hit] = ix[start_hit]
        done |= start_hit

    for _ in range(max_steps):
        if done.all():
            break
        take_x = tmx <= tmy
        t_cur = np.minimum(tmx, tmy)

        ix = np.where(take_x, ix + stepx, ix)
        iy = np.where(take_x, iy, iy + stepy)
        tmx = np.where(take_x, tmx + tdx, tmx)
        tmy = np.where(take_x, tmy, tmy + tdy)

        oob = (ix < 0) | (ix >= W) | (iy < 0) | (iy >= H)
        beyond = t_cur > max_range
        newly_done = oob | beyond
        check = ~done & ~newly_done
        if check.any():
            ci = np.clip(iy, 0, H - 1)
            cj = np.clip(ix, 0, W - 1)
            blocked = check & g[ci, cj]
            if blocked.any():
                dist[blocked] = t_cur[blocked]
                hit[blocked] = True
                rows[blocked] = iy[blocked]
                cols[blocked] = ix[blocked]
                newly_done = newly_done | blocked
        done |= newly_done

    return dist, hit, rows, cols


def lidar_scan(scene, pose, n_beams=120, max_range=LIDAR_MAX_RANGE, fov_deg=360.0,
               noise_std=0.0, rng=None, grid=None):
    """一帧 2D 激光雷达。返回 (n_beams,) 距离（米，未命中为 max_range）。"""
    if fov_deg >= 360.0:
        ang = np.linspace(-np.pi, np.pi, n_beams, endpoint=False)
    else:
        half = np.deg2rad(fov_deg) / 2
        ang = np.linspace(-half, half, n_beams)
    ang = ang + pose[2]
    d, _, _, _ = raycast(scene, pose[:2], ang, max_range=max_range, grid=grid)
    if noise_std > 0:
        r = rng if rng is not None else np.random.default_rng(0)
        d = np.clip(d + r.normal(0, noise_std, d.shape), 0.05, max_range)
    return d


def _shade(rgb, d, max_range):
    """按距离做亮度衰减（近亮远暗），返回 (...,3) uint8。"""
    f = np.clip(1.0 - 0.75 * (d / max_range), 0.25, 1.0)
    return np.clip(np.asarray(rgb, dtype=np.float64) * f[..., None], 0, 255).astype(np.uint8)


def _shift_mask(a, dr, dc):
    """布尔图平移（out[r,c] = a[r-dr, c-dc]），越界填 False。"""
    out = np.zeros_like(a)
    H, W = a.shape
    r0, r1 = max(0, dr), min(H, H + dr)
    c0, c1 = max(0, dc), min(W, W + dc)
    if r1 <= r0 or c1 <= c0:
        return out
    out[r0:r1, c0:c1] = a[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return out


def light_mask(scene, light_dir, max_len=6.0):
    """方向光下的**受光图**：True = 该格未被墙体遮挡（被光照）。

    做法：沿光线行进方向逐步回溯，用栅格平移累积遮挡（比逐格射线快 ~100 倍）。
    结果按 (场景, 方向) 缓存 —— 同一场景同一太阳方位只算一次。

    这是论文1《嵌入式视觉可行走路径识别》里「阴影/逆光工况」的真实成因：
    地面出现大面积阴影 → 深度/分割在阴影边界失效 → 路径偏移。
    """
    key = ("light", round(float(light_dir) % (2 * np.pi), 3), round(max_len, 2))
    cache = getattr(scene, "_light_cache", None)
    if cache is None:
        cache = {}
        scene._light_cache = cache
    if key in cache:
        return cache[key]
    occ = scene.wall_grid
    du, dv = np.cos(light_dir), np.sin(light_dir)      # col(x) / row(y) 分量
    K = int(max_len / CELL)
    shadow = np.zeros_like(occ)
    for k in range(1, K + 1):
        d = k * CELL
        dr = int(round(d * dv))
        dc = int(round(d * du))
        if dr == 0 and dc == 0:
            continue
        shadow |= _shift_mask(occ, dr, dc)              # 朝光源方向回溯
    lit = ~shadow
    cache[key] = lit
    return lit


def _draw_vlog_person(img, depth, zbuf, p, x, y, th, f, horizon, cam_h,
                      width, height, max_range, fog_strength, fog_c, hfov_deg):
    """在首帧画面上绘制带朝向/外观的 Vlog 人物 sprite（仅 `appearance` 行人走此路径）。

    渲染结构（自上而下，占身高比例）：
      0–17%  头部：头发 + 脸（正面有大面积肤色；背面全是头发；侧面半脸）
      17–20% 颈部（肤色）
      20–58% 上衣（appearance["upper"]）
      58–100% 下装（appearance["lower"]）
    正面/背面/侧面由人物朝向 `p.heading` 与「人物→相机」方向的夹角决定 —— 让
    「正面可见性」成为**图像可观测**的量，而不是读真值。
    """
    app = getattr(p, "appearance", None) or {}
    upper = VLOG_COLORS.get(app.get("upper", "blue"), VLOG_COLORS["blue"])
    lower = VLOG_COLORS.get(app.get("lower", "green"), VLOG_COLORS["green"])
    skin = np.asarray(VLOG_SKIN_RGB, dtype=np.float64)
    hair = np.asarray(VLOG_HAIR_RGB, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)

    pxy = np.asarray(p.xy, dtype=np.float64)
    relv = pxy - np.array([x, y])
    d = float(np.hypot(relv[0], relv[1]))
    if d < 1e-3 or d > max_range:
        return
    ang = np.arctan2(relv[1], relv[0]) - th
    ang = (ang + np.pi) % (2 * np.pi) - np.pi
    if abs(ang) > np.deg2rad(hfov_deg) / 2 * 1.4:
        return

    half = float(getattr(p, "radius", 0.25))
    oh = float(getattr(p, "height", 1.70))
    cx = int(round((width - 1) / 2.0 + f * np.tan(ang)))
    half_px = max(1, int(round(f * half / d)))
    c0, c1 = cx - half_px, cx + half_px + 1
    if c1 <= 0 or c0 >= width:
        return
    c0c, c1c = max(0, c0), min(width, c1)

    full_r0 = horizon - f * (oh - cam_h) / d
    full_r1 = horizon + f * cam_h / d
    full_h = max(full_r1 - full_r0, 1.0)
    r0 = int(np.clip(np.floor(full_r0), 0, height))
    r1 = int(np.clip(np.ceil(full_r1), 0, height))
    if r1 <= r0:
        return

    sub = zbuf[c0c:c1c]
    vis = d < sub
    if not vis.any():
        return
    vis_mask = np.zeros((r1 - r0, c1c - c0c), dtype=bool)
    vis_mask[:, vis] = True

    # 人物朝向 vs 相机视线（人物→相机）
    heading = float(getattr(p, "heading", ang + th + np.pi))
    to_cam = np.arctan2(y - pxy[1], x - pxy[0])
    cos_face = float(np.cos(to_cam - heading))
    if cos_face > 0.35:
        view = "front"
    elif cos_face < -0.35:
        view = "back"
    else:
        view = "side"
    # 侧面时哪一半是脸（用叉积符号决定左右）
    cross = float(np.sin(to_cam - heading))

    df = 1.0 - 0.75 * (d / max_range)
    fw = fog_strength * d / max_range

    def _shade(base, rows_n):
        sh = base * df
        sh = sh * (1.0 - fw) + fog_c * fw
        rloc = np.linspace(0.78, 1.0, max(rows_n, 1))[:, None]
        return np.clip(sh[None, :] * rloc, 0, 255).astype(np.uint8)

    nr = r1 - r0
    nc = c1c - c0c
    fr = (np.arange(r0, r1) + 0.5 - full_r0) / full_h          # 0=头顶 1=脚底
    cols_px = np.arange(c0c, c1c, dtype=np.float64)
    col_head = (cols_px - cx) / max(1.0, 0.36 * half_px)      # 头部局部列坐标 ±1
    mask = np.zeros((nr, nc), dtype=bool)
    rgb_block = np.zeros((nr, nc, 3), dtype=np.uint8)

    def _fill(row_sel, col_sel, shade_rgb):
        if not np.any(row_sel) or not np.any(col_sel):
            return
        m = np.outer(row_sel, col_sel) & vis_mask
        mask[m] = True
        ys = np.where(row_sel)[0]
        xs = np.where(col_sel)[0]
        col_for_rows = shade_rgb[ys]
        rgb_block[np.ix_(ys, xs)] = col_for_rows[:, None, :]

    # 腿/下装（底部）
    sel_leg = fr >= 0.58
    _fill(sel_leg, np.ones(nc, dtype=bool), _shade(lower, nr))
    # 上衣
    sel_up = (fr >= 0.20) & (fr < 0.58)
    _fill(sel_up, np.ones(nc, dtype=bool), _shade(upper, nr))
    # 颈部
    sel_neck = (fr >= 0.17) & (fr < 0.20)
    _fill(sel_neck, np.abs(col_head) <= 0.45, _shade(skin, nr))
    # 头部外轮廓：仅 |col_head| <= 1.0
    in_head_cols = np.abs(col_head) <= 1.0
    sel_head = fr < 0.17
    # 基础头发色（背面/头顶/两侧）
    _fill(sel_head, in_head_cols, _shade(hair, nr))
    if view != "back":
        # 脸部区域（椭圆）——正面大、侧面半边
        for ri in np.where(sel_head)[0]:
            frv = float(fr[ri])
            if frv < 0.045:
                continue
            em = ((col_head / 0.80) ** 2 + ((frv - 0.105) / 0.080) ** 2) <= 1.0
            if view == "side":
                em &= (col_head > 0.0) if cross >= 0 else (col_head < 0.0)
            if not em.any():
                continue
            m = em & in_head_cols & vis_mask[ri]
            if not m.any():
                continue
            sh = _shade(skin, nr)[ri]
            rgb_block[ri, m] = sh
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return
    block = img[r0:r1, c0c:c1c, :]
    block[ys, xs] = rgb_block[ys, xs]
    dblock = depth[r0:r1, c0c:c1c]
    dblock[ys, xs] = d
    col_any = mask.any(axis=0)
    zbuf[c0c:c1c] = np.where(col_any, d, zbuf[c0c:c1c])


def render(scene, pose, pedestrians=(), width=160, height=120,
           hfov_deg=CAMERA_HFOV_DEG, max_range=LIDAR_MAX_RANGE,
           cam_h=CAMERA_HEIGHT, ceiling=(238, 238, 244), floor=(206, 200, 188),
           texture=True, fog_strength=0.45, fog_color=(150, 160, 175),
           light_dir=None, light_strength=1.0, glare=0.0, gloss=0.0,
           exposure=1.0, flat_wall=False, return_depth=False):
    """第一人称 RGB 渲染（针孔模型 + 逐列深度测试）。

    为缩小 sim-to-real 视觉差距，加入三项廉价但有效的真实感处理：
    - **纹理**：墙体按命中格的哈希做逐格色彩抖动
    - **光照**：墙面垂直渐变 + 地面按透视距离衰减
    - **雾化**：按距离向雾色混合

    新增**真实退化几何**（对齐论文1 的逆光/反光/无纹理工况）：
    - `light_dir`：**方向光方向**（光线行进方向，弧度）→ 按 `light_mask`
      在地面/墙面投出**真实的遮挡阴影**（墙后走廊变暗）；
    - `glare`：光源入镜时的**眩光/过曝泛白**（论文1：WDR 被击穿 → 掩码溢出）；
    - `gloss`：**镜面反光地面**（大理石/环氧地坪）沿光向拉出的高光带；
    - `exposure`：全局曝光（<1 变暗，模拟弱光/傍晚）；
    - `flat_wall`：**纯白无纹理墙**（论文1 的失效边界：掩码溢出墙面）。

    Returns:
        img (height, width, 3) uint8
    """
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    f = (width / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)   # 焦距（像素）
    horizon = height / 2.0
    fog_c = np.asarray(fog_color, dtype=np.float64)

    cols_px = np.arange(width, dtype=np.float64)
    ang_off = np.arctan((cols_px - (width - 1) / 2.0) / f)
    dist_wall, _, wrow, wcol = raycast(scene, (x, y), ang_off + th, max_range=max_range,
                                       grid=scene.wall_grid)

    rows_idx = np.arange(height)[:, None]
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = np.array(ceiling, dtype=np.uint8)
    # **深度缓冲**（米）：天花板=无穷远（用 max_range 占位）、地面按透视距离、
    # 墙体按命中距离、sprite 按其距离 —— 供深度相机观测/双模态消融使用。
    depth = np.full((height, width), float(max_range), dtype=np.float32)

    # ---- 地面：按透视行距计算深度并衰减 ----
    below = rows_idx - horizon
    floor_dist = np.where(below > 0.5, f * cam_h / np.maximum(below, 0.5), max_range)
    floor_dist = np.clip(floor_dist, 0.1, max_range)
    fsh = np.asarray(floor, dtype=np.float64)[None, None, :] * \
        np.clip(1.0 - 0.72 * floor_dist / max_range, 0.2, 1.0)[:, :, None]
    fog_f = np.clip(fog_strength * floor_dist / max_range, 0.0, 1.0)[:, :, None]
    fsh = fsh * (1 - fog_f) + fog_c[None, None, :] * fog_f
    mask_floor_all = below > 0.5
    img[:] = np.where(mask_floor_all[..., None], np.clip(fsh, 0, 255).astype(np.uint8), img)
    depth[:] = np.where(mask_floor_all, np.broadcast_to(floor_dist, (height, width)),
                        depth)

    # ---- 方向光：地面阴影 + 镜面高光带 ----
    lit = None
    if light_dir is not None:
        lit = light_mask(scene, light_dir)
        sc = scene
        ang = ang_off[None, :] + th
        wx = x + floor_dist * np.cos(ang)
        wy = y + floor_dist * np.sin(ang)
        gc_ = np.clip(((wx - sc.bounds[0]) / CELL).astype(np.int64), 0, sc.W - 1)
        gr_ = np.clip(((wy - sc.bounds[2]) / CELL).astype(np.int64), 0, sc.H - 1)
        shadow_f = lit[gr_, gc_].astype(np.float64)[:, :, None]
        fsh = fsh * (1.0 - 0.45 * (1.0 - shadow_f) * light_strength)
        if gloss > 0.0:
            du, dv = np.cos(light_dir), np.sin(light_dir)
            rel_x = wx - x
            rel_y = wy - y
            perp = np.abs(-dv * rel_x + du * rel_y)          # 到光轴的垂距
            band = np.exp(-(perp / 0.35) ** 2)
            fall = np.clip(1.0 - floor_dist / max_range, 0.0, 1.0) ** 0.5
            fsh = fsh + (255.0 * 0.45 * gloss * band * fall)[:, :, None]
        img[:] = np.where(mask_floor_all[..., None],
                          np.clip(fsh, 0, 255).astype(np.uint8), img)

    # ---- 墙体列 ----
    if flat_wall:
        # 纯白无纹理墙（论文1 失效边界）：无逐格抖动、无垂直渐变
        wall_rgb = np.array((238, 238, 238), dtype=np.float64)
    else:
        wall_rgb = np.array(SEMANTICS[1][1], dtype=np.float64)
    hw = SEMANTICS[1][2]
    d_safe = np.maximum(dist_wall, 1e-3)
    topf = horizon - f * (hw - cam_h) / d_safe
    botf = horizon + f * cam_h / d_safe
    top = np.clip(np.round(topf), 0, height).astype(np.int64)
    bot = np.clip(np.round(botf), 0, height).astype(np.int64)

    # 纹理：命中格哈希 → 逐列抖动系数
    if texture and not flat_wall:
        ri = np.clip(wrow, 0, scene.H - 1)
        ci = np.clip(wcol, 0, scene.W - 1)
        hsh = ((ri * 73856093) ^ (ci * 19349663)) % 997
        tex = 0.90 + 0.20 * (hsh / 996.0)
    else:
        tex = np.ones(width)

    base = wall_rgb[None, :] * tex[:, None]
    dist_f = 1.0 - 0.75 * (dist_wall / max_range)
    fog_w = np.clip(fog_strength * dist_wall / max_range, 0.0, 1.0)
    wall_col = base * dist_f[:, None]
    wall_col = wall_col * (1 - fog_w[:, None]) + fog_c[None, :] * fog_w[:, None]
    if lit is not None:
        # 墙的受光：取命中格沿光向再前进一格（代表墙面朝向光的一侧）
        du, dv = np.cos(light_dir), np.sin(light_dir)
        gr_ = np.clip(wrow + int(round(0.5 * dv)), 0, scene.H - 1)
        gc_ = np.clip(wcol + int(round(0.5 * du)), 0, scene.W - 1)
        w_lit = lit[gr_, gc_].astype(np.float64)[:, None]
        wall_col = wall_col * (1.0 - 0.35 * (1.0 - w_lit) * light_strength)

    mask_wall = (rows_idx >= top[None, :]) & (rows_idx < bot[None, :])
    span = np.maximum(bot - top, 1)[None, :]
    rel = np.clip((rows_idx - top[None, :]) / span, 0.0, 1.0)   # 0=顶 1=底
    light = np.ones_like(rel) if flat_wall else (0.78 + 0.22 * rel)
    wall_px = wall_col[None, :, :] * light[..., None]
    img[:] = np.where(mask_wall[..., None], np.clip(wall_px, 0, 255).astype(np.uint8), img)
    depth[:] = np.where(mask_wall, np.broadcast_to(dist_wall, (height, width)), depth)

    zbuf = dist_wall.copy()

    # ---- sprite：家具 + 行人 ----
    sprites = [(o.xy, o.half, o.height, o.rgb) for o in scene.objects]
    vlog_persons = []
    for p in pedestrians:
        # **颜色/身高优先取行人自带的**：跟随任务的目标穿「可辨识的马甲」，
        # 硬编码肤色会让目标与普通行人无法区分（实测：目标被画成肤色后
        # 检测器在 2 m 处只找到 3 px 的红块 —— 因为根本没有红块）。
        # 带 `appearance` 的 Vlog 人物走独立的朝向/外观 sprite 路径，
        # 旧跟随任务的纯色马甲 sprite 完全保持原样（E11 回归逐位不变）。
        if getattr(p, "appearance", None) is not None:
            vlog_persons.append(p)
            continue
        sprites.append((np.asarray(p.xy),
                        float(getattr(p, "radius", 0.25)),
                        float(getattr(p, "height", 1.70)),
                        np.asarray(getattr(p, "rgb", (214, 168, 132)),
                                   dtype=np.uint8)))

    for xy, half, oh, rgb in sprites:
        relv = np.asarray(xy, dtype=np.float64) - np.array([x, y])
        d = float(np.hypot(relv[0], relv[1]))
        if d < 1e-3 or d > max_range:
            continue
        ang = np.arctan2(relv[1], relv[0]) - th
        ang = (ang + np.pi) % (2 * np.pi) - np.pi
        if abs(ang) > np.deg2rad(hfov_deg) / 2 * 1.4:
            continue

        cx = int(round((width - 1) / 2.0 + f * np.tan(ang)))
        half_px = max(1, int(round(f * half / d)))
        c0, c1 = cx - half_px, cx + half_px + 1
        if c1 <= 0 or c0 >= width:
            continue
        c0c, c1c = max(0, c0), min(width, c1)

        r0 = int(np.clip(np.floor(horizon - f * (oh - cam_h) / d), 0, height))
        r1 = int(np.clip(np.ceil(horizon + f * cam_h / d), 0, height))
        if r1 <= r0:
            continue

        df = 1.0 - 0.75 * (d / max_range)
        fw = fog_strength * d / max_range
        shade = np.asarray(rgb, dtype=np.float64) * df
        shade = shade * (1 - fw) + fog_c * fw
        # sprite 垂直光照：朝地面略亮
        rloc = np.linspace(0.78, 1.0, max(r1 - r0, 1))[:, None]
        col2 = np.clip(shade[None, :] * rloc, 0, 255)

        sub = zbuf[c0c:c1c]
        vis = d < sub
        if not vis.any():
            continue
        cols_sel = np.where(vis)[0]
        block = img[r0:r1, c0c:c1c, :]
        # col2 为逐行色 (nrows,3)，按选中的列广播
        block[:, cols_sel] = col2[:, None, :].astype(np.uint8)
        dblock = depth[r0:r1, c0c:c1c]
        dblock[:, cols_sel] = d
        zbuf[c0c:c1c] = np.where(vis, d, sub)

    for p in vlog_persons:
        _draw_vlog_person(img, depth, zbuf, p, x, y, th, f, horizon, cam_h,
                          width, height, max_range, fog_strength, fog_c,
                          hfov_deg)

    # ---- 全局曝光 + 逆光眩光（光源入镜 → 过曝泛白，论文1 的 WDR 击穿）----
    out = img.astype(np.float64)
    if exposure != 1.0:
        out *= float(exposure)
    if glare > 0.0 and light_dir is not None:
        src = light_dir + np.pi                      # 光源所在方向
        da = (src - th + np.pi) % (2 * np.pi) - np.pi
        if abs(da) < np.deg2rad(hfov_deg) / 2.0:
            xs = (width - 1) / 2.0 + f * np.tan(da)
            ys = 0.18 * height                       # 光源偏画面上方
            dx = (np.arange(width)[None, :] - xs) / (0.45 * width)
            dy = (np.arange(height)[:, None] - ys) / (0.55 * height)
            w = glare * np.exp(-(dx ** 2 + dy ** 2))
            w = np.clip(w, 0.0, 1.0)[:, :, None]
            out = out * (1.0 - w) + 255.0 * w        # 泛白（高光溢出）
    img = np.clip(out, 0, 255).astype(np.uint8)
    return (img, depth) if return_depth else img


def photometric_augment(img, rng, strength=0.25):
    """域随机化：亮度 / 对比度 / 伽马 / 色偏 / 噪声。

    用于缩小 sim-to-real 视觉差距（E1），也可作为微调时的数据增强。
    """
    x = img.astype(np.float32) / 255.0
    bright = 1.0 + rng.uniform(-strength, strength)
    contrast = 1.0 + rng.uniform(-strength, strength)
    gamma = np.exp(rng.uniform(-0.35, 0.35))
    x = np.clip(x * bright, 0, 1)
    x = np.clip((x - 0.5) * contrast + 0.5, 0, 1)
    x = np.power(x, gamma)
    cast = 1.0 + rng.uniform(-strength * 0.4, strength * 0.4, size=3).astype(np.float32)
    x = np.clip(x * cast[None, None, :], 0, 1)
    if rng.random() < 0.7:
        x = x + rng.normal(0, 0.02 + 0.03 * rng.random(), x.shape).astype(np.float32)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def render_topdown(scene, pose=None, scale=24, pedestrians=(), goal=None):
    """俯视图（用于论文插图与调试）。"""
    H, W = scene.sem.shape
    img = scene.rgb.copy()
    if scale != 1:
        img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
    if pose is not None:
        r, c = scene.w2c(pose[:2])
        rr, cc = int(r * scale), int(c * scale)
        s = max(2, scale // 3)
        img[max(0, rr - s):rr + s, max(0, cc - s):cc + s] = (255, 40, 40)
    for p in pedestrians:
        r, c = scene.w2c(p.xy)
        rr, cc = int(r * scale), int(c * scale)
        s = max(2, scale // 4)
        img[max(0, rr - s):rr + s, max(0, cc - s):cc + s] = (240, 170, 60)
    if goal is not None:
        r, c = scene.w2c(goal)
        rr, cc = int(r * scale), int(c * scale)
        s = max(3, scale // 2)
        img[max(0, rr - s):rr + s, max(0, cc - s):cc + s] = (30, 200, 30)
    return img
