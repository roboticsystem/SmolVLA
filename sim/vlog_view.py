"""Vlog 电子平视 / 构图纠正的几何与虚拟相机（D3）。

核心事实
--------
物理相机低位固定（仿真 cam_h = 0.35 m，无云台），拍站立人脸时天然是仰视；
近距还会把头顶裁出画面上沿。零新增硬件下能做的「视角纠正」是：

1. 相机旋转单应（无深度依赖）：虚拟相机与原始相机只差一个旋转 R，
   因此 `H = K_v R K_r^{-1}` 对任意深度都精确成立；
2. 电子俯仰/偏航/变焦：从原始（或更广角）画面重采样出虚拟平视构图；
3. 机器人主动距离/朝向/构图闭环：先保证头部进入可采集 FOV，再做虚拟视角。

相机坐标系约定（与 `sim/sensors.py::render` 的针孔投影一致）：
    x = 画面右，y = 画面上（向上），z = 相机前方；
    f = (W / 2) / tan(hfov / 2)，cx = (W - 1) / 2，cy = H / 2；
    u = cx + f * (x / z)，v = cy - f * (y / z)。

虚拟相机自由度为 `yaw`（向右为正）、`pitch`（向上为正）、`zoom ≥ 1`，
零滚转（保持地平线水平）。
"""
from __future__ import annotations

import numpy as np

from .sensors import CAMERA_HEIGHT, CAMERA_HFOV_DEG

__all__ = [
    "intrinsics", "pixel_to_dir", "project_dir", "camera_axes", "virtual_view",
    "solve_view_for_target", "view_errors", "selftest",
]


def intrinsics(width: int, height: int, hfov_deg: float = CAMERA_HFOV_DEG,
               zoom: float = 1.0):
    """返回 `(f, cx, cy)`；`zoom` 为数字变焦倍数（>1 放大/裁剪，不改变原始 FOV）。"""
    f = (float(width) / 2.0) / np.tan(np.deg2rad(float(hfov_deg)) / 2.0)
    return float(f * zoom), (float(width) - 1.0) / 2.0, float(height) / 2.0


def pixel_to_dir(u, v, width: int, height: int, hfov_deg: float = CAMERA_HFOV_DEG,
                 zoom: float = 1.0):
    """像素坐标 → 相机坐标系单位方向（x 右 / y 上 / z 前）。支持标量与数组。"""
    f, cx, cy = intrinsics(width, height, hfov_deg, zoom)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    d = np.stack([(u - cx) / f, (cy - v) / f, np.ones_like(u)], axis=-1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def project_dir(d, width: int, height: int, hfov_deg: float = CAMERA_HFOV_DEG,
                zoom: float = 1.0):
    """相机坐标系方向 → 像素坐标 `(u, v, valid)`。`z<=0`（相机背后）标为无效。"""
    f, cx, cy = intrinsics(width, height, hfov_deg, zoom)
    d = np.asarray(d, dtype=np.float64)
    z = d[..., 2]
    valid = z > 1e-6
    zz = np.where(valid, z, 1.0)
    u = cx + f * d[..., 0] / zz
    v = cy - f * d[..., 1] / zz
    return u, v, valid


def camera_axes(yaw_deg: float, pitch_deg: float):
    """零滚转虚拟相机在原始相机坐标系中的 `(right, up, forward)` 基向量。

    yaw 向右为正、pitch 向上为正。
    """
    a = np.deg2rad(float(yaw_deg))
    e = np.deg2rad(float(pitch_deg))
    fwd = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)],
                   dtype=np.float64)
    right = np.array([np.cos(a), 0.0, -np.sin(a)], dtype=np.float64)
    # x(right) × y(up) = z(forward) ⇒ up = forward × right
    up = np.cross(fwd, right)
    up /= np.linalg.norm(up)
    return right, up, fwd


def virtual_view(img, yaw_deg: float = 0.0, pitch_deg: float = 0.0,
                 zoom: float = 1.0, hfov_deg: float = CAMERA_HFOV_DEG,
                 out_size=None, raw_valid=None):
    """从原始画面合成虚拟相机视角（纯旋转单应 + 裁剪/变焦）。

    Args:
        img: (H,W,3) uint8 原始第一人称画面（水平光轴、低位相机）。
        yaw_deg/pitch_deg: 虚拟相机相对原相机的偏航（右正）/俯仰（上正）。
        zoom: 数字变焦倍数；>1 时输出画面对应更窄的虚拟 FOV（裁剪放大）。
        out_size: 可选 `(W_out, H_out)`，默认与原始一致。
        raw_valid: 可选 (H,W) bool 掩码（有效原始像素）；无效区输出黑。

    Returns:
        out_img (H_out,W_out,3) uint8, valid (H_out,W_out) bool
    """
    img = np.asarray(img)
    H, W = img.shape[:2]
    if out_size is None:
        Wo, Ho = W, H
    else:
        Wo, Ho = int(out_size[0]), int(out_size[1])
    r_c, u_c, f_c = camera_axes(yaw_deg, pitch_deg)
    # 虚拟输出像素 → 原始相机方向 → 原始像素坐标
    f_o, cxo, cyo = intrinsics(Wo, Ho, hfov_deg, zoom * (float(Wo) / float(W)))
    us, vs = np.meshgrid(np.arange(Wo, dtype=np.float64),
                         np.arange(Ho, dtype=np.float64))
    dx = (us - cxo) / f_o
    dy = (cyo - vs) / f_o
    # 方向 = dx * right + dy * up + 1 * forward（在原始相机坐标）
    dirs = (dx[..., None] * r_c[None, None, :] +
            dy[..., None] * u_c[None, None, :] +
            f_c[None, None, :])
    f_r, cxr, cyr = intrinsics(W, H, hfov_deg, 1.0)
    z = dirs[..., 2]
    valid = z > 1e-6
    zz = np.where(valid, z, 1.0)
    ur = cxr + f_r * dirs[..., 0] / zz
    vr = cyr - f_r * dirs[..., 1] / zz
    valid &= (ur >= -0.5) & (ur <= W - 0.5) & (vr >= -0.5) & (vr <= H - 0.5)
    if raw_valid is not None:
        iv = np.clip(np.round(vr).astype(np.int64), 0, H - 1)
        iu = np.clip(np.round(ur).astype(np.int64), 0, W - 1)
        valid &= np.asarray(raw_valid, dtype=bool)[iv, iu]

    from scipy import ndimage as ndi
    coords = np.stack([vr, ur], axis=0)
    out = np.zeros((Ho, Wo, 3), dtype=np.float64)
    for ch in range(3):
        out[..., ch] = ndi.map_coordinates(
            img[..., ch].astype(np.float64), coords, order=1, mode="nearest")
    out[~valid] = 0.0
    return np.clip(out, 0, 255).astype(np.uint8), valid


def solve_view_for_target(d_raw, target_u: float, target_v: float,
                          width: int, height: int,
                          hfov_deg: float = CAMERA_HFOV_DEG,
                          zoom: float = 1.0, out_size=None, iters: int = 8):
    """求虚拟相机 `(yaw_deg, pitch_deg)`，使原始方向 `d_raw` 落到目标像素 `(target_u, target_v)`。

    `target_u/target_v` 为输出画面像素坐标；输出尺寸 `out_size=(Wo,Ho)`（默认宽高同输入）。
    """
    d = np.asarray(d_raw, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    if out_size is None:
        Wo, Ho = int(width), int(height)
    else:
        Wo, Ho = int(out_size[0]), int(out_size[1])
    f_v, cx_o, cy_o = intrinsics(Wo, Ho, hfov_deg,
                                 zoom * (float(Wo) / float(width)))
    dx = (float(target_u) - cx_o) / f_v
    dy = (cy_o - float(target_v)) / f_v
    # 初值：目标方向本身
    yaw = float(np.rad2deg(np.arctan2(d[0], d[2])))
    pitch = float(np.rad2deg(np.arcsin(np.clip(d[1], -1.0, 1.0))))
    for _ in range(int(iters)):
        r, u, f = camera_axes(yaw, pitch)
        f_new = d - dx * r - dy * u
        n = float(np.linalg.norm(f_new))
        if n < 1e-9:
            break
        f_new = f_new / n
        yaw = float(np.rad2deg(np.arctan2(f_new[0], f_new[2])))
        pitch = float(np.rad2deg(np.arcsin(np.clip(f_new[1], -1.0, 1.0))))
    return yaw, pitch


def view_errors(d_raw, yaw_deg: float, pitch_deg: float, zoom: float,
                width: int, height: int, hfov_deg: float = CAMERA_HFOV_DEG,
                out_size=None):
    """给定原始方向与虚拟相机参数，返回其虚拟像素坐标 `(u, v, in_front)`。"""
    if out_size is None:
        Wo, Ho = int(width), int(height)
    else:
        Wo, Ho = int(out_size[0]), int(out_size[1])
    r, u, f = camera_axes(yaw_deg, pitch_deg)
    d = np.asarray(d_raw, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    xv, yv, zv = float(d @ r), float(d @ u), float(d @ f)
    f_v, cx, cy = intrinsics(Wo, Ho, hfov_deg, zoom * (float(Wo) / float(width)))
    if zv <= 1e-6:
        return float("nan"), float("nan"), False
    return cx + f_v * xv / zv, cy - f_v * yv / zv, True


def selftest(verbose: bool = True):
    """几何自测：旋转单应/构图求解/像素往返误差。返回最大误差字典。"""
    W, H = 160, 120
    hfov = CAMERA_HFOV_DEG
    rng = np.random.default_rng(0)
    max_reproj = 0.0
    max_solve = 0.0
    for _ in range(100):
        # 随机相机坐标系方向（前方 z>0）
        u = rng.uniform(0, W - 1)
        v = rng.uniform(0, H - 1)
        d = pixel_to_dir(u, v, W, H, hfov)
        yaw, pitch = solve_view_for_target(d, 0.5 * W, 0.38 * H, W, H, hfov)
        uo, vo, ok = view_errors(d, yaw, pitch, 1.0, W, H, hfov)
        err = float(np.hypot(uo - 0.5 * W, vo - 0.38 * H)) if ok else 1e9
        max_solve = max(max_solve, err)
        # 向量化重投影：像素→方向→像素
        u2, v2, ok2 = project_dir(d, W, H, hfov)
        e2 = float(np.hypot(u2 - u, v2 - v)) if bool(ok2) else 1e9
        max_reproj = max(max_reproj, e2)
        # virtual_view 采样同一点应落到目标像素附近（反向采样：核对映射一致性）
        # 用 view_errors 的映射在 virtual_view 的采样公式中闭合
    # 构图：已知 target 应映射到虚拟目标像素
    res = {"max_pixel_reproj_px": max_reproj, "max_view_solve_px": max_solve}
    if verbose:
        print("[vlog_view selftest]", res)
    return res


if __name__ == "__main__":
    selftest()
