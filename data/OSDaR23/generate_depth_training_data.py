"""
================================================================================
OSDaR23 LiDAR → rgb_highres_center 深度投影脚本 (v3 - 训练数据生成版)
================================================================================

功能概述:
  将 OSDaR23 数据集的 LiDAR 点云投影到 rgb_highres_center 相机图像平面，
  生成可直接用于单目深度估计模型（如 Depth Anything V2）微调的训练数据。

核心决策（基于验证实验）:
  - 标定来源: 使用 per-sequence JSON labels 文件
    (calibration.txt 存在 highres/lowres 外参互换 + cy 偏差 254px 的问题)
  - 变换方向: T_ref→cam = inv(extrinsic)，extrinsic 为 JSON 中的 pose_wrt_parent
  - 深度定义: z-depth（相机光轴方向深度），非欧氏距离
  - 畸变处理: 显式施加 OpenCV 五参数畸变模型，投影到原始畸变图像坐标
  - 多帧累积: 默认 5 帧（静态假设），可配置

输出结构:
  OSDaR23/
  └── train_data/                        ← 训练数据根目录
      ├── rgb/                           ← RGB 图像（从原始目录软链接）
      │   ├── {seq}_{frame_id}.png
      │   └── ...
      ├── depth/                         ← 稀疏深度图 (uint16, 单位 cm)
      │   ├── {seq}_{frame_id}.png       ← 读取后 / 100.0 即为米
      │   └── ...
      ├── splits/
      │   ├── train.txt                  ← 训练集文件名列表（无扩展名）
      │   └── val.txt                    ← 验证集文件名列表
      ├── vis/                           ← 可视化检查（不参与训练）
      │   ├── sanity_{name}.jpg
      │   └── ...
      └── stats/
          ├── frame_stats.csv            ← 逐帧统计
          └── global_summary.txt         ← 全局汇总

训练时读取方式:
  rgb   = cv2.imread("train_data/rgb/xxx.png", cv2.IMREAD_COLOR)
  depth = cv2.imread("train_data/depth/xxx.png", cv2.IMREAD_UNCHANGED)
  depth_m = depth.astype(np.float32) / 100.0   # uint16 cm → float32 m
  mask  = depth_m > 0                           # 有效像素掩码

用法:
  python data/OSDaR23/generate_depth_training_data.py --data-root /path/to/raw/OSDaR23
  输出在指定数据集根目录的 train_data/ 下。

依赖:
  pip install opencv-python numpy open3d
================================================================================
"""

import argparse
import os
import re
import json
import glob
import csv
import random
import cv2
import numpy as np
import open3d as o3d
from collections import OrderedDict


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  全局配置 —— 修改这里即可控制全部行为                                   ║
# ╚═══════════════════════════════════════════════════════════════════════╝

# ---------- 路径 ----------
CAMERA_NAME = "rgb_highres_center"         # 目标相机（正前方高分辨率）
OUTPUT_DIR_NAME = "train_data"             # 输出子目录名

# ---------- 图像尺寸 ----------
IMAGE_WIDTH = 4112                         # 原始图像宽度
IMAGE_HEIGHT = 2504                        # 原始图像高度

# ---------- 深度范围 (米) ----------
MIN_DEPTH = 0.1                            # 最小有效深度，过滤噪声
MAX_DEPTH = 120.0                          # 最大有效深度，过滤离群点

# ---------- 存储格式 ----------
# uint16 能表示 0~65535，以 cm 为单位可覆盖 0~655.35m，远超 MAX_DEPTH
DEPTH_SCALE = 100.0                        # 米→cm 的乘数

# ---------- 多帧 LiDAR 累积 ----------
# 将相邻帧的点云合并到当前帧，提升稀疏深度图密度
# = 1: 不累积（仅当前帧）
# = 5: 向前后各取 2 帧（推荐，覆盖率可提升 3~5 倍）
# = 10: 向前后各取 4~5 帧（适合静止/极低速场景）
# 注意: 累积基于"静态场景"假设，高速行驶时帧间运动会导致 ghost artifact
ACCUMULATE_FRAMES = 5

# ---------- 最低有效像素阈值 ----------
# 若某帧投影后有效像素数低于此值，跳过该帧（可能是遮挡或标定异常帧）
MIN_VALID_PIXELS = 100

# ---------- 训练/验证集划分 ----------
VAL_RATIO = 0.1                            # 验证集占比（按帧数）
SPLIT_SEED = 42                            # 随机种子，保证可复现

# ---------- 可视化 ----------
VIS_MAX_DEPTH = 80.0                       # 伪彩图的深度上限（米）
VIS_DILATE_K = 5                           # 可视化时膨胀核大小（仅视觉用途）
MAX_SANITY_PER_SEQ = 10                    # 每个子序列最多保存多少张 sanity 图

# ---------- 数值保护 ----------
MAX_NORM_COORD = 5.0                       # 归一化平面坐标的绝对值上限

# ---------- 日志 ----------
VERBOSE = True                             # 是否打印详细进度


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  1. 标定参数读取（从 JSON labels 文件）                                 ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def find_json_labels(seq_path):
    """
    在子序列目录中查找 OpenLABEL 格式的 *_labels.json 文件。

    OSDaR23 每个子序列都有一个 JSON 标注文件，其中包含:
      - streams: 各传感器的内参 (camera_matrix, distortion_coeffs)
      - coordinate_systems: 各传感器的外参 (translation, quaternion)
      - frames: 逐帧的目标检测标注 (我们不使用这部分)

    命名注意:
      子序列目录名可能含点号: 1_calibration_1.1
      但 JSON 文件名用下划线替代: 1_calibration_1_1_labels.json
      因此需要模糊匹配。

    搜索顺序:
      1. 子序列目录内
      2. 子序列目录同级（某些数据集版本的 JSON 放在父目录）

    返回:
      找到则返回文件路径 (str)，否则返回 None
    """
    # 策略 1: 在子序列目录中直接找
    candidates = glob.glob(os.path.join(seq_path, "*_labels.json"))
    if candidates:
        return sorted(candidates)[0]

    # 策略 2: 在父目录中找（用序列名匹配）
    parent = os.path.dirname(seq_path)
    seq_name = os.path.basename(seq_path)

    # 精确匹配
    candidates = glob.glob(os.path.join(parent, f"{seq_name}*_labels.json"))
    if candidates:
        return sorted(candidates)[0]

    # 模糊匹配: 将目录名中的 "." 替换为 "_" 后再匹配
    # 例如目录 "1_calibration_1.1" → 尝试匹配 "1_calibration_1_1*_labels.json"
    fuzzy_name = seq_name.replace(".", "_")
    candidates = glob.glob(os.path.join(parent, f"{fuzzy_name}*_labels.json"))
    if candidates:
        return sorted(candidates)[0]

    # 策略 3: 在子序列目录内用模糊匹配
    candidates = glob.glob(os.path.join(seq_path, f"{fuzzy_name}*_labels.json"))
    if candidates:
        return sorted(candidates)[0]

    return None


def quaternion_to_rotation_matrix(w, x, y, z):
    """
    四元数 → 3×3 旋转矩阵。

    参数:
      w, x, y, z: 四元数的四个分量（标量在前）

    返回:
      R: (3, 3) np.float64 旋转矩阵
    """
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - z*w),       2*(x*z + y*w)      ],
        [2*(x*y + z*w),       1 - 2*(x*x + z*z),   2*(y*z - x*w)      ],
        [2*(x*z - y*w),       2*(y*z + x*w),        1 - 2*(x*x + y*y) ]
    ], dtype=np.float64)


def load_calibration_from_json(json_path, camera_name):
    """
    从 OpenLABEL JSON 文件中读取指定相机的标定参数。

    JSON 结构说明:
      openlabel.streams.{camera}.stream_properties.intrinsics_pinhole:
        - camera_matrix: 长度 12 的 flat array (3×4 行主序)
        - distortion_coeffs: [k1, k2, p1, p2, k3]
        - width_px, height_px

      openlabel.coordinate_systems.{camera}:
        - pose_wrt_parent.translation: [x, y, z] 相机在参考系中的位置
        - pose_wrt_parent.quaternion:  [qx, qy, qz, qw]  ← 注意顺序!

    关于外参的理解:
      JSON 中的 pose_wrt_parent 给出的是「相机在参考系 (base) 中的位姿」，
      即 T_base←cam。要将参考系中的点变换到相机系，需要取逆:
        T_ref→cam = inv(T_base←cam)

    参数:
      json_path:   JSON 文件路径
      camera_name: 相机名称，如 "rgb_highres_center"

    返回:
      intrinsic:   (3, 3) 内参矩阵 K
      extrinsic:   (4, 4) 齐次变换矩阵 T_base←cam
      dist_coeffs: (5,) 畸变系数 [k1, k2, p1, p2, k3]
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ol = data["openlabel"]

    # ---- 内参 ----
    stream = ol["streams"][camera_name]["stream_properties"]["intrinsics_pinhole"]

    # camera_matrix 是 3×4 行主序 flat array: [fx,0,cx,0, 0,fy,cy,0, 0,0,1,0]
    # 我们只取左 3×3 部分
    cm_3x4 = np.array(stream["camera_matrix"], dtype=np.float64).reshape(3, 4)
    intrinsic = cm_3x4[:, :3]

    # 畸变系数
    dist_coeffs = np.array(stream["distortion_coeffs"], dtype=np.float64)

    # ---- 外参 ----
    cs = ol["coordinate_systems"][camera_name]
    translation = np.array(cs["pose_wrt_parent"]["translation"], dtype=np.float64)

    # JSON 中四元数格式: [qx, qy, qz, qw]
    qx, qy, qz, qw = cs["pose_wrt_parent"]["quaternion"]
    R = quaternion_to_rotation_matrix(qw, qx, qy, qz)

    # 组装 4×4 齐次变换矩阵
    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, :3] = R
    extrinsic[:3, 3] = translation

    return intrinsic, extrinsic, dist_coeffs


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  2. 点云加载与坐标变换                                                  ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def load_point_cloud(pcd_path):
    """
    使用 Open3D 读取 PCD 格式点云文件。

    OSDaR23 的 LiDAR 点云已在参考坐标系 (base frame) 中，
    坐标系定义: X=行驶方向(前), Y=左, Z=上。

    返回:
      points: (N, 3) np.float64
    """
    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"点云形状异常: {pcd_path}, shape={points.shape}")
    return points


def transform_points(points, T):
    """
    4×4 齐次变换。

    参数:
      points: (N, 3) 原始坐标
      T:      (4, 4) 变换矩阵

    返回:
      (N, 3) 变换后的坐标

    实现:
      [x']     [R  t] [x]
      [y']  =  [   ] [y]
      [z']     [0  1] [z]
      [ 1]            [1]
    """
    N = points.shape[0]
    # 拼接齐次坐标: (N, 3) → (N, 4)
    pts_h = np.hstack([points, np.ones((N, 1), dtype=np.float64)])
    # 矩阵乘法: (4, 4) @ (4, N) → (4, N) → 转置取前 3 列
    return (T @ pts_h.T).T[:, :3]


def physical_to_optical(pts_cam):
    """
    OSDaR23 相机物理坐标系 → 标准光学坐标系。

    OSDaR23 物理系 (继承自参考系):
      X = 前 (行驶方向)
      Y = 左
      Z = 上

    标准光学坐标系 (OpenCV 惯例):
      x = 右     → x_opt = -Y_phys
      y = 下     → y_opt = -Z_phys
      z = 前(光轴) → z_opt = X_phys

    返回:
      x_opt, y_opt, z_opt: 各为 (N,) 数组
    """
    return -pts_cam[:, 1], -pts_cam[:, 2], pts_cam[:, 0]


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  3. 投影流水线                                                         ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def apply_distortion(xn, yn, dist_coeffs):
    """
    对归一化平面坐标施加 OpenCV 五参数径向-切向畸变模型。

    模型公式:
      r² = xn² + yn²
      radial = 1 + k1·r² + k2·r⁴ + k3·r⁶
      x_dist = xn·radial + 2·p1·xn·yn + p2·(r² + 2·xn²)
      y_dist = yn·radial + p1·(r² + 2·yn²) + 2·p2·xn·yn

    dist_coeffs 顺序: [k1, k2, p1, p2, k3]
    (与 OpenCV 的 cv2.projectPoints 一致)

    参数:
      xn, yn:      (M,) 归一化像平面坐标
      dist_coeffs: (5,) 或更短，缺失的系数视为 0

    返回:
      x_dist, y_dist: (M,) 畸变后的归一化坐标
    """
    # 安全解包，不足的补 0
    k1 = dist_coeffs[0] if dist_coeffs.size >= 1 else 0.0
    k2 = dist_coeffs[1] if dist_coeffs.size >= 2 else 0.0
    p1 = dist_coeffs[2] if dist_coeffs.size >= 3 else 0.0
    p2 = dist_coeffs[3] if dist_coeffs.size >= 4 else 0.0
    k3 = dist_coeffs[4] if dist_coeffs.size >= 5 else 0.0

    r2 = xn * xn + yn * yn
    r4 = r2 * r2
    r6 = r4 * r2

    # 径向畸变
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6

    # 切向畸变
    x_tang = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    y_tang = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn

    x_dist = xn * radial + x_tang
    y_dist = yn * radial + y_tang

    return x_dist, y_dist


def project_points_to_image(points_ref, intrinsic, dist_coeffs, T_ref2cam,
                            width, height, min_depth, max_depth):
    """
    完整投影流水线: 参考系 3D 点 → 图像像素坐标 + z-depth。

    流程:
      ① 外参变换: 参考系 → 相机物理系  (T_ref2cam)
      ② 坐标转换: 物理系 → 光学系      (physical_to_optical)
      ③ 深度过滤: 只保留 min_depth < z < max_depth 的点
      ④ 归一化:   xn = x/z,  yn = y/z
      ⑤ 数值保护: 过滤 NaN/Inf 和极端归一化坐标
      ⑥ 畸变:     施加 OpenCV 五参数模型
      ⑦ 内参映射: u = fx·xd + cx,  v = fy·yd + cy
      ⑧ 边界裁剪: 0 ≤ u < width,  0 ≤ v < height

    参数:
      points_ref: (N, 3) 参考系点云
      intrinsic:  (3, 3) 内参矩阵 K
      dist_coeffs:(5,)   畸变系数
      T_ref2cam:  (4, 4) 参考系 → 相机系 变换矩阵
      width, height:     图像尺寸
      min_depth, max_depth: 深度有效范围 (米)

    返回:
      u:     (M,) int32   像素列坐标
      v:     (M,) int32   像素行坐标
      z:     (M,) float32 z-depth (米)
      stats: dict         各阶段的点数统计
    """
    N_total = points_ref.shape[0]

    # ① 外参变换
    pts_cam = transform_points(points_ref, T_ref2cam)

    # ② 物理系 → 光学系
    x, y, z = physical_to_optical(pts_cam)

    # ③ 深度过滤
    depth_mask = (z > min_depth) & (z < max_depth)
    x, y, z = x[depth_mask], y[depth_mask], z[depth_mask]
    N_forward = x.shape[0]

    if N_forward == 0:
        return _empty_proj_result(N_total)

    # ④ 归一化像平面
    xn = x / z
    yn = y / z

    # ⑤ 数值保护: 过滤 NaN/Inf 和超出合理视场的极端点
    valid = (np.isfinite(xn) & np.isfinite(yn)
             & (np.abs(xn) < MAX_NORM_COORD)
             & (np.abs(yn) < MAX_NORM_COORD))
    xn, yn, z = xn[valid], yn[valid], z[valid]

    if xn.shape[0] == 0:
        return _empty_proj_result(N_total, N_forward)

    # ⑥ 施加畸变
    xd, yd = apply_distortion(xn, yn, dist_coeffs)

    # 畸变后再次过滤非法值
    valid2 = np.isfinite(xd) & np.isfinite(yd)
    xd, yd, z = xd[valid2], yd[valid2], z[valid2]

    if xd.shape[0] == 0:
        return _empty_proj_result(N_total, N_forward)

    # ⑦ 内参映射: 归一化坐标 → 像素坐标
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    u_float = fx * xd + cx
    v_float = fy * yd + cy

    # 像素坐标也可能出现非法值（极端畸变）或超出 int32 安全范围的极大值。
    # isfinite 只能拦截 NaN/Inf，但 1e15 这样的 finite 值在 astype(int32) 时
    # 仍会溢出，触发 RuntimeWarning: invalid value encountered in cast。
    # 因此额外添加一个宽松的数值范围保护（远大于任何合理像素坐标）。
    INT32_SAFE = 1e7   # int32 最大值约 2.1e9，这里取保守上限
    valid3 = (np.isfinite(u_float) & np.isfinite(v_float)
              & (np.abs(u_float) < INT32_SAFE)
              & (np.abs(v_float) < INT32_SAFE))
    u_float, v_float, z = u_float[valid3], v_float[valid3], z[valid3]

    # 四舍五入到整数像素（此时不会再触发 RuntimeWarning）
    u = np.round(u_float).astype(np.int32)
    v = np.round(v_float).astype(np.int32)

    # ⑧ 图像边界裁剪
    in_img = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z = u[in_img], v[in_img], z[in_img].astype(np.float32)

    stats = {
        "N_total": int(N_total),
        "N_forward": int(N_forward),
        "N_in_image": int(z.shape[0]),
    }
    return u, v, z, stats


def _empty_proj_result(N_total, N_forward=0):
    """投影结果为空时的返回值。"""
    stats = {"N_total": int(N_total), "N_forward": int(N_forward), "N_in_image": 0}
    e = np.empty((0,), dtype=np.int32)
    return e, e, np.empty((0,), dtype=np.float32), stats


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  4. 深度图生成与统计                                                    ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def make_depth_map(u, v, z, height, width):
    """
    将稀疏投影点写入 2D 深度图。

    遮挡处理: 同一像素有多个点投影时，保留最近的深度 (z 最小)。
    使用 np.minimum.at 实现高效的 scatter-min 操作。

    参数:
      u, v: (M,) int32 像素坐标
      z:    (M,) float32 深度值 (米)
      height, width: 图像尺寸

    返回:
      depth_map: (H, W) float32, 单位米, 0.0 表示无效
    """
    # 初始化为 inf，方便用 minimum.at 取最小值
    depth_map = np.full((height, width), np.inf, dtype=np.float32)
    if z.shape[0] > 0:
        np.minimum.at(depth_map, (v, u), z)
    # inf → 0 (无效)
    depth_map[~np.isfinite(depth_map)] = 0.0
    return depth_map


def depth_stats(depth_map):
    """
    计算深度图的基本统计量。

    返回 dict:
      valid_pixels: 有效像素数
      coverage:     有效像素占比
      min/median/max_depth: 深度分布
    """
    valid = depth_map[depth_map > 0]
    n = int(valid.size)
    total = depth_map.shape[0] * depth_map.shape[1]
    return {
        "valid_pixels": n,
        "coverage": n / total if total > 0 else 0.0,
        "min_depth": float(valid.min()) if n > 0 else 0.0,
        "median_depth": float(np.median(valid)) if n > 0 else 0.0,
        "max_depth": float(valid.max()) if n > 0 else 0.0,
    }


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  5. 多帧 LiDAR 累积                                                    ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def accumulate_lidar(target_idx, pcd_paths, num_frames):
    """
    将目标帧前后若干帧的 LiDAR 点云合并，提升稀疏深度覆盖率。

    原理:
      OSDaR23 的 LiDAR 点云已在全局参考系 (base frame) 中。
      在"静态场景"假设下（列车短时间内位移可忽略），
      直接将相邻帧的点云 concat 即可获得更密集的深度监督。

    适用性:
      ✓ 站台停靠、低速进站、等待信号  → 效果好
      △ 中低速行驶 (~30km/h)           → 可接受，远处略有模糊
      ✗ 高速行驶 (>60km/h)             → 会产生 ghost artifact

    参数:
      target_idx: 目标帧在有序列表中的索引
      pcd_paths:  按时间排序的 PCD 文件路径列表
      num_frames: 累积的总帧数（包括目标帧自身）

    返回:
      points: (N_acc, 3) 累积后的点云
    """
    if num_frames <= 1:
        return load_point_cloud(pcd_paths[target_idx])

    # 前后各取 half 帧
    half = (num_frames - 1) // 2
    total = len(pcd_paths)
    start = max(0, target_idx - half)
    end = min(total, target_idx + half + 1)

    all_pts = []
    for i in range(start, end):
        all_pts.append(load_point_cloud(pcd_paths[i]))

    return np.vstack(all_pts)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  6. 可视化工具（仅供人工检查，不参与训练）                                  ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def depth_to_colormap(depth_map, vis_max=80.0, dilate_k=5):
    """
    深度图 → 固定范围伪彩色图。

    使用 TURBO colormap（比 JET 更均匀的感知色图）。
    depth == 0 的区域保持黑色。
    可选膨胀：让稀疏点在可视化时更醒目（仅影响显示，不影响数据）。
    """
    norm = np.clip(depth_map / vis_max, 0.0, 1.0)
    norm_u8 = (norm * 255).astype(np.uint8)

    if dilate_k > 1:
        kernel = np.ones((dilate_k, dilate_k), np.uint8)
        norm_u8 = cv2.dilate(norm_u8, kernel, iterations=1)

    color = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
    color[norm_u8 == 0] = [0, 0, 0]
    return color


def make_sanity_image(rgb_bgr, depth_map, vis_max=80.0):
    """
    生成三联 sanity check 图: [原图 | 伪彩深度 | RGB+深度叠加]。

    用途: 人工检查投影是否与图像内容对齐。
    重点观察: 电线杆、轨道边缘、信号灯处的深度颜色是否与物体位置一致。

    参数:
      rgb_bgr:   (H, W, 3) BGR 格式 (cv2.imread 的默认输出)
      depth_map: (H, W) float32 深度图

    返回:
      panel: (H, W*3, 3) uint8 三联图
    """
    # 伪彩深度图（膨胀后更醒目）
    color = depth_to_colormap(depth_map, vis_max, VIS_DILATE_K)

    # RGB + 深度叠加（不膨胀，保持精确位置）
    color_no_dilate = depth_to_colormap(depth_map, vis_max, dilate_k=1)
    overlay = rgb_bgr.copy()
    valid = depth_map > 0
    overlay[valid] = (0.35 * rgb_bgr[valid] + 0.65 * color_no_dilate[valid]).astype(np.uint8)

    # 水平拼接
    return np.concatenate([rgb_bgr, color, overlay], axis=1)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  7. 帧匹配与序列处理                                                    ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def build_frame_dict(file_list):
    """
    建立 frame_id → file_path 的映射。

    OSDaR23 文件命名规则: {frame_id}_{timestamp}.{ext}
    例如: 012_1631441453.300000030.png → frame_id = "012"

    使用 basename.split('_')[0] 提取 frame_id。
    同一传感器内 frame_id 不应重复。
    """
    d = OrderedDict()
    for f in file_list:
        key = os.path.basename(f).split("_")[0]
        if key in d:
            raise ValueError(f"重复 frame_id={key}，请检查数据: {f}")
        d[key] = f
    return d


def process_one_sequence(seq_path, intrinsic, dist_coeffs, T_ref2cam,
                         out_rgb_dir, out_depth_dir, out_vis_dir, out_stats_dir):
    """
    处理单个 OSDaR23 子序列，生成该序列的全部训练数据。

    工作流程:
      1. 扫描 RGB 和 LiDAR 文件，按 frame_id 配对
      2. 对每一对:
         a. 加载点云（可选多帧累积）
         b. 投影到图像平面
         c. 生成稀疏深度图
         d. 保存 RGB 软链接 + uint16 深度图 + 可视化
      3. 输出逐帧统计 CSV

    输出文件命名: {seq_name}_{frame_id}.png
    例如: 1_calibration_1.1_012.png

    参数:
      seq_path:      子序列目录路径
      intrinsic:     (3, 3) 内参
      dist_coeffs:   (5,) 畸变系数
      T_ref2cam:     (4, 4) 参考系→相机系变换
      out_*_dir:     各类输出的目标目录

    返回:
      frame_records: list of dict, 成功处理的帧信息（用于后续划分 train/val）
      summary: dict, 序列级统计
    """
    rgb_dir = os.path.join(seq_path, CAMERA_NAME)
    lidar_dir = os.path.join(seq_path, "lidar")

    # 检查目录存在性
    if not os.path.isdir(rgb_dir) or not os.path.isdir(lidar_dir):
        return [], None

    rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
    lidar_files = sorted(glob.glob(os.path.join(lidar_dir, "*.pcd")))

    if not rgb_files or not lidar_files:
        return [], None

    seq_name = os.path.basename(seq_path)

    # 建立 LiDAR frame_id → path 映射，以及有序列表（用于多帧累积）
    lidar_dict = build_frame_dict(lidar_files)
    lidar_keys = list(lidar_dict.keys())
    lidar_paths_sorted = [lidar_dict[k] for k in lidar_keys]
    lidar_key2idx = {k: i for i, k in enumerate(lidar_keys)}

    # 逐帧统计 CSV
    csv_path = os.path.join(out_stats_dir, f"{seq_name}_frame_stats.csv")
    csv_fields = [
        "name", "seq", "frame_id",
        "acc_frames", "N_total", "N_forward", "N_in_image",
        "valid_px", "coverage", "min_d", "median_d", "max_d",
    ]

    frame_records = []       # 成功帧信息
    coverage_list = []       # 覆盖率统计
    sanity_count = 0         # 已保存 sanity 图数量

    print(f"  处理: {seq_name} | RGB={len(rgb_files)} | LiDAR={len(lidar_files)}")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

        for rgb_path in rgb_files:
            rgb_name = os.path.basename(rgb_path)
            frame_id = rgb_name.split("_")[0]

            # 跳过没有对应 LiDAR 的帧
            if frame_id not in lidar_dict:
                continue

            # ---------- 加载点云 ----------
            if ACCUMULATE_FRAMES > 1 and frame_id in lidar_key2idx:
                idx = lidar_key2idx[frame_id]
                points = accumulate_lidar(idx, lidar_paths_sorted, ACCUMULATE_FRAMES)
            else:
                points = load_point_cloud(lidar_dict[frame_id])

            # ---------- 投影 ----------
            u, v, z, proj_stats = project_points_to_image(
                points, intrinsic, dist_coeffs, T_ref2cam,
                IMAGE_WIDTH, IMAGE_HEIGHT, MIN_DEPTH, MAX_DEPTH
            )

            # ---------- 生成深度图 ----------
            dm = make_depth_map(u, v, z, IMAGE_HEIGHT, IMAGE_WIDTH)
            ds = depth_stats(dm)

            # 跳过有效像素过少的帧
            if ds["valid_pixels"] < MIN_VALID_PIXELS:
                continue

            # ---------- 输出文件名: {seq}_{frameId}.png ----------
            out_name = f"{seq_name}_{frame_id}.png"
            stem = f"{seq_name}_{frame_id}"  # 无扩展名，用于 split 文件

            # ---------- 保存 RGB (优先软链接，失败则硬拷贝) ----------
            rgb_link = os.path.join(out_rgb_dir, out_name)
            if not os.path.exists(rgb_link):
                try:
                    os.symlink(os.path.abspath(rgb_path), rgb_link)
                except OSError:
                    # Windows 或无权限时回退为复制文件
                    import shutil
                    shutil.copy2(rgb_path, rgb_link)

            # ---------- 保存 uint16 深度图 (单位: cm) ----------
            depth_u16 = np.clip(dm * DEPTH_SCALE, 0, 65535).astype(np.uint16)
            cv2.imwrite(os.path.join(out_depth_dir, out_name), depth_u16)

            # ---------- 保存 sanity check 图 ----------
            if sanity_count < MAX_SANITY_PER_SEQ:
                rgb_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
                if rgb_bgr is not None:
                    panel = make_sanity_image(rgb_bgr, dm, VIS_MAX_DEPTH)
                    # sanity 图用 jpg 节省空间
                    vis_name = f"sanity_{seq_name}_{frame_id}.jpg"
                    cv2.imwrite(
                        os.path.join(out_vis_dir, vis_name),
                        panel,
                        [cv2.IMWRITE_JPEG_QUALITY, 85]
                    )
                    sanity_count += 1

            # ---------- 记录 ----------
            frame_records.append({
                "stem": stem,
                "seq": seq_name,
                "frame_id": frame_id,
                "coverage": ds["coverage"],
            })
            coverage_list.append(ds["coverage"])

            # CSV 行
            writer.writerow({
                "name": stem,
                "seq": seq_name,
                "frame_id": frame_id,
                "acc_frames": ACCUMULATE_FRAMES,
                "N_total": proj_stats["N_total"],
                "N_forward": proj_stats["N_forward"],
                "N_in_image": proj_stats["N_in_image"],
                "valid_px": ds["valid_pixels"],
                "coverage": f"{ds['coverage']:.8f}",
                "min_d": f"{ds['min_depth']:.4f}",
                "median_d": f"{ds['median_depth']:.4f}",
                "max_d": f"{ds['max_depth']:.4f}",
            })

            # 打印进度
            if VERBOSE and (len(frame_records) % 50 == 0 or len(frame_records) == 1):
                print(f"    [{len(frame_records):4d}] {stem}: "
                      f"valid_px={ds['valid_pixels']:6d}, "
                      f"coverage={ds['coverage']:.4%}")

    # 序列级汇总
    summary = {
        "sequence": seq_name,
        "num_frames": len(frame_records),
        "avg_coverage": float(np.mean(coverage_list)) if coverage_list else 0.0,
    }
    print(f"    完成: {len(frame_records)} 帧, "
          f"avg_coverage={summary['avg_coverage']:.4%}")

    return frame_records, summary


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  8. 训练/验证集划分                                                     ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def split_train_val(frame_records, val_ratio=0.1, seed=42):
    """
    将帧列表随机划分为训练集和验证集。

    划分策略:
      - 按帧级别随机划分（非按序列级别），保证 train/val 覆盖所有场景
      - 使用固定随机种子，保证可复现
      - 如果总帧数很少（<20），验证集至少保留 1 帧

    参数:
      frame_records: list of dict, 每个元素包含 "stem" 字段
      val_ratio:     验证集占比
      seed:          随机种子

    返回:
      train_stems: list of str (无扩展名的文件名)
      val_stems:   list of str
    """
    stems = [r["stem"] for r in frame_records]
    rng = random.Random(seed)
    rng.shuffle(stems)

    n_val = max(1, int(len(stems) * val_ratio))
    val_stems = sorted(stems[:n_val])
    train_stems = sorted(stems[n_val:])

    return train_stems, val_stems


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  9. 主函数                                                              ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def main():
    """
    主入口: 遍历所有子序列，生成完整训练数据集。
    """

    parser = argparse.ArgumentParser(description="从原始 OSDaR23 序列生成深度训练数据")
    parser.add_argument("--data-root", required=True, help="包含原始序列的 OSDaR23 根目录")
    data_root = os.path.abspath(parser.parse_args().data_root)
    if not os.path.isdir(data_root):
        parser.error(f"数据集目录不存在: {data_root}")

    # ================================================================
    # 第 1 步: 创建输出目录结构
    # ================================================================
    out_root = os.path.join(data_root, OUTPUT_DIR_NAME)
    out_rgb_dir   = os.path.join(out_root, "rgb")
    out_depth_dir = os.path.join(out_root, "depth")
    out_vis_dir   = os.path.join(out_root, "vis")
    out_stats_dir = os.path.join(out_root, "stats")
    out_split_dir = os.path.join(out_root, "splits")

    for d in [out_rgb_dir, out_depth_dir, out_vis_dir, out_stats_dir, out_split_dir]:
        os.makedirs(d, exist_ok=True)

    print("=" * 70)
    print("OSDaR23 深度训练数据生成 v3")
    print("=" * 70)
    print(f"  数据集目录:   {data_root}")
    print(f"  输出目录:     {out_root}")
    print(f"  标定来源:     JSON labels (per-sequence)")
    print(f"  目标相机:     {CAMERA_NAME}")
    print(f"  多帧累积:     {ACCUMULATE_FRAMES} 帧")
    print(f"  深度范围:     [{MIN_DEPTH}, {MAX_DEPTH}] m")
    print(f"  最低有效像素: {MIN_VALID_PIXELS}")
    print(f"  验证集占比:   {VAL_RATIO:.0%}")
    print("=" * 70)

    # ================================================================
    # 第 2 步: 遍历所有子序列
    # ================================================================
    all_records = []      # 所有成功帧的记录
    all_summaries = []    # 所有序列的汇总

    for seq_dir in sorted(os.listdir(data_root)):
        seq_path = os.path.join(data_root, seq_dir)
        if not os.path.isdir(seq_path):
            continue

        # 跳过输出目录自身
        if seq_dir == OUTPUT_DIR_NAME:
            continue

        # ---- 查找并读取 JSON 标定 ----
        json_path = find_json_labels(seq_path)
        if json_path is None:
            if VERBOSE:
                print(f"\n  [跳过] {seq_dir}: 未找到 *_labels.json")
            continue

        try:
            intrinsic, extrinsic, dist_coeffs = load_calibration_from_json(
                json_path, CAMERA_NAME
            )
        except (KeyError, ValueError) as e:
            print(f"\n  [跳过] {seq_dir}: 标定读取失败 - {e}")
            continue

        # T_ref→cam = inv(T_base←cam)
        T_ref2cam = np.linalg.inv(extrinsic)

        if VERBOSE:
            print(f"\n[序列] {seq_dir}")
            print(f"  JSON: {os.path.basename(json_path)}")
            print(f"  K: fx={intrinsic[0,0]:.2f}, fy={intrinsic[1,1]:.2f}, "
                  f"cx={intrinsic[0,2]:.2f}, cy={intrinsic[1,2]:.2f}")
            print(f"  cam pos (in ref): "
                  f"[{extrinsic[0,3]:.3f}, {extrinsic[1,3]:.3f}, {extrinsic[2,3]:.3f}]")

        # ---- 处理该序列 ----
        records, summary = process_one_sequence(
            seq_path=seq_path,
            intrinsic=intrinsic,
            dist_coeffs=dist_coeffs,
            T_ref2cam=T_ref2cam,
            out_rgb_dir=out_rgb_dir,
            out_depth_dir=out_depth_dir,
            out_vis_dir=out_vis_dir,
            out_stats_dir=out_stats_dir,
        )

        all_records.extend(records)
        if summary:
            all_summaries.append(summary)

    # ================================================================
    # 第 3 步: 生成 train/val 划分文件
    # ================================================================
    if not all_records:
        print("\n未处理到任何有效帧，请检查数据目录结构。")
        return

    train_stems, val_stems = split_train_val(all_records, VAL_RATIO, SPLIT_SEED)

    # 写入 train.txt 和 val.txt
    # 每行一个文件名 (无扩展名)，训练时自行拼接 rgb/ 和 depth/ 前缀
    with open(os.path.join(out_split_dir, "train.txt"), "w") as f:
        f.write("\n".join(train_stems) + "\n")

    with open(os.path.join(out_split_dir, "val.txt"), "w") as f:
        f.write("\n".join(val_stems) + "\n")

    # ================================================================
    # 第 4 步: 输出全局统计汇总
    # ================================================================
    total_frames = len(all_records)
    avg_cov = np.mean([r["coverage"] for r in all_records])
    avg_valid_px = avg_cov * IMAGE_WIDTH * IMAGE_HEIGHT

    summary_path = os.path.join(out_stats_dir, "global_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("OSDaR23 深度训练数据生成 - 全局汇总\n")
        f.write("=" * 50 + "\n")
        f.write(f"标定来源:       JSON labels\n")
        f.write(f"目标相机:       {CAMERA_NAME}\n")
        f.write(f"图像尺寸:       {IMAGE_WIDTH} x {IMAGE_HEIGHT}\n")
        f.write(f"深度范围:       [{MIN_DEPTH}, {MAX_DEPTH}] m\n")
        f.write(f"多帧累积:       {ACCUMULATE_FRAMES} 帧\n")
        f.write(f"深度存储:       uint16, 单位 cm (÷100 恢复米)\n")
        f.write(f"总有效帧数:     {total_frames}\n")
        f.write(f"训练集:         {len(train_stems)} 帧\n")
        f.write(f"验证集:         {len(val_stems)} 帧\n")
        f.write(f"平均覆盖率:     {avg_cov:.4%}\n")
        f.write(f"平均有效像素:   {avg_valid_px:.0f} / {IMAGE_WIDTH*IMAGE_HEIGHT}\n")
        f.write(f"随机种子:       {SPLIT_SEED}\n")
        f.write("=" * 50 + "\n\n")

        f.write("各序列统计:\n")
        for s in all_summaries:
            f.write(f"  {s['sequence']:40s}  "
                    f"frames={s['num_frames']:4d}  "
                    f"avg_cov={s['avg_coverage']:.4%}\n")

    # 打印最终报告
    print("\n" + "=" * 70)
    print("数据生成完成!")
    print("=" * 70)
    print(f"  输出目录:     {out_root}")
    print(f"  总有效帧:     {total_frames}")
    print(f"  训练集:       {len(train_stems)} 帧")
    print(f"  验证集:       {len(val_stems)} 帧")
    print(f"  平均覆盖率:   {avg_cov:.4%}")
    print(f"  平均有效像素: {avg_valid_px:.0f} / {IMAGE_WIDTH * IMAGE_HEIGHT}")
    print()
    print("输出文件:")
    print(f"  RGB 图像:     {out_rgb_dir}/")
    print(f"  深度 GT:      {out_depth_dir}/")
    print(f"  可视化:       {out_vis_dir}/")
    print(f"  划分文件:     {out_split_dir}/train.txt, val.txt")
    print(f"  统计信息:     {out_stats_dir}/")
    print()
    print("训练时读取示例:")
    print("  stem = open('train_data/splits/train.txt').readline().strip()")
    print("  rgb  = cv2.imread(f'train_data/rgb/{stem}.png')")
    print("  dep  = cv2.imread(f'train_data/depth/{stem}.png', cv2.IMREAD_UNCHANGED)")
    print("  dep_m = dep.astype(np.float32) / 100.0  # cm → m")
    print("  mask  = dep_m > 0")
    print("=" * 70)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  入口                                                                   ║
# ╚═══════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    main()
