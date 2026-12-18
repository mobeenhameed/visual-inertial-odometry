"""
Absolute trajectory error (ATE) with SE(3) alignment (Umeyama / Horn),
compatible with the workflow described in rpg_trajectory_evaluation
(https://github.com/uzh-rpg/rpg_trajectory_evaluation).

Translation RMSE ATE: sqrt(mean(||e_i||^2)) with e_i = p_gt_i - (R @ p_est_i + t).
"""
import os

import numpy as np

from utils import to_quaternion, to_rotation


def se3_align_points(p_est, p_gt):
    """
    Least-squares rigid transform mapping estimate positions to ground truth.

    Parameters
    ----------
    p_est, p_gt : (N, 3) arrays, matched by index (same timestamps).

    Returns
    -------
    R : (3, 3)
    t : (3,)
    """
    p_est = np.asarray(p_est, dtype=float)
    p_gt = np.asarray(p_gt, dtype=float)
    if p_est.shape != p_gt.shape or p_est.ndim != 2 or p_est.shape[1] != 3:
        raise ValueError('p_est and p_gt must be (N, 3) with identical shape.')
    n = p_est.shape[0]
    if n < 3:
        raise ValueError('Need at least 3 poses for SE(3) alignment.')

    mu_e = np.mean(p_est, axis=0)
    mu_g = np.mean(p_gt, axis=0)
    pe = p_est - mu_e
    pg = p_gt - mu_g
    h = pe.T @ pg
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt = vt.copy()
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = mu_g - r @ mu_e
    return r, t


def apply_se3_rows(p, r, t):
    """Apply R, t to each row p_i -> R @ p_i + t."""
    p = np.asarray(p, dtype=float)
    return (r @ p.T).T + t


def interpolate_gt_positions(gt_t, gt_p, query_t):
    """Linear interpolation of GT positions at query timestamps (seconds)."""
    gt_t = np.asarray(gt_t, dtype=float).ravel()
    gt_p = np.asarray(gt_p, dtype=float)
    if gt_p.ndim != 2 or gt_p.shape[1] != 3:
        raise ValueError('gt_p must be (N, 3).')
    order = np.argsort(gt_t)
    gt_t = gt_t[order]
    gt_p = gt_p[order]
    qt = np.asarray(query_t, dtype=float).ravel()
    qt = np.clip(qt, gt_t[0], gt_t[-1])
    px = np.interp(qt, gt_t, gt_p[:, 0])
    py = np.interp(qt, gt_t, gt_p[:, 1])
    pz = np.interp(qt, gt_t, gt_p[:, 2])
    return np.column_stack([px, py, pz])


def compute_ate_se3(t_est, p_est, gt_t, gt_p):
    """
    Interpolate GT at estimate times, SE(3)-align estimate to GT, return errors.

    Returns
    -------
    dict with keys: R, t, p_gt_interp, p_est_aligned, trans_errors (N,),
    rmse_ate, mean_ate, median_ate, max_ate, std_ate, sse
    """
    t_est = np.asarray(t_est, dtype=float).ravel()
    p_est = np.asarray(p_est, dtype=float)
    if len(t_est) != len(p_est):
        raise ValueError('t_est and p_est length mismatch.')
    p_gt_i = interpolate_gt_positions(gt_t, gt_p, t_est)
    r, t = se3_align_points(p_est, p_gt_i)
    p_al = apply_se3_rows(p_est, r, t)
    diff = p_al - p_gt_i
    te = np.linalg.norm(diff, axis=1)
    rmse = float(np.sqrt(np.mean(te ** 2)))
    rmse_axis = np.sqrt(np.mean(diff ** 2, axis=0))
    return {
        'R': r,
        't': t,
        'p_gt_interp': p_gt_i,
        'p_est_aligned': p_al,
        'trans_errors': te,
        'rmse_ate': rmse,
        'mean_ate': float(np.mean(te)),
        'median_ate': float(np.median(te)),
        'max_ate': float(np.max(te)),
        'std_ate': float(np.std(te)),
        'sse': float(np.sum(te ** 2)),
        'rmse_axis_x': float(rmse_axis[0]),
        'rmse_axis_y': float(rmse_axis[1]),
        'rmse_axis_z': float(rmse_axis[2]),
    }


def _cam_world_rotation_from_gt_quat(q_wxyz, r_imu_cam):
    """World orientation of cam0 from EuRoC body quaternion (w,x,y,z) and R_imu_cam."""
    q = np.asarray(q_wxyz, dtype=float)
    q_msckf = np.array([q[1], q[2], q[3], q[0]])
    r_world_imu = to_rotation(q_msckf).T
    return r_world_imu @ r_imu_cam


def ground_truth_cam0_timeseries(euroc_dataset, t_cam0_imu, t_min=None, t_max=None):
    """
    Timestamps and cam0 positions in the map frame (same convention as dataset.py).
    """
    ts = []
    rows = []
    for msg in euroc_dataset.groundtruth:
        if t_max is not None and msg.timestamp > t_max + 1e-3:
            break
        if t_min is not None and msg.timestamp < t_min - 1e-3:
            continue
        q = msg.q
        q_msckf = np.array([q[1], q[2], q[3], q[0]])
        r_iw = to_rotation(q_msckf).T
        ts.append(msg.timestamp)
        rows.append(msg.p + r_iw @ t_cam0_imu)
    if not rows:
        return np.zeros(0, dtype=float), np.zeros((0, 3), dtype=float)
    return np.asarray(ts, dtype=float), np.asarray(rows, dtype=float)


def ground_truth_cam0_stamped_poses(euroc_dataset, t_cam0_imu, r_imu_cam0, t_min=None, t_max=None):
    """
    For RPG export: timestamps, cam0 position, quaternion (qx,qy,qz,qw) in JPL [x,y,z,w]
    matching utils.to_quaternion (same as stamped file convention used with MSCKF export).
    """
    ts = []
    pos = []
    quat = []
    for msg in euroc_dataset.groundtruth:
        if t_max is not None and msg.timestamp > t_max + 1e-3:
            break
        if t_min is not None and msg.timestamp < t_min - 1e-3:
            continue
        q = msg.q
        q_msckf = np.array([q[1], q[2], q[3], q[0]])
        r_iw = to_rotation(q_msckf).T
        p_cam = msg.p + r_iw @ t_cam0_imu
        r_wc = _cam_world_rotation_from_gt_quat(msg.q, r_imu_cam0)
        q_xyzw = to_quaternion(r_wc)
        ts.append(msg.timestamp)
        pos.append(p_cam)
        quat.append(q_xyzw)
    if not ts:
        return (
            np.zeros(0, dtype=float),
            np.zeros((0, 3), dtype=float),
            np.zeros((0, 4), dtype=float),
        )
    return (
        np.asarray(ts, dtype=float),
        np.asarray(pos, dtype=float),
        np.asarray(quat, dtype=float),
    )


def write_stamped_traj(path, timestamps, positions, quaternions_xyzw):
    """
    RPG format: # timestamp tx ty tz qx qy qz qw
    quaternions_xyzw: (N, 4) in [qx, qy, qz, w] (utils / JPL scalar last).
    """
    with open(path, 'w', encoding='utf-8') as f:
        f.write('# timestamp tx ty tz qx qy qz qw\n')
        for t, p, q in zip(timestamps, positions, quaternions_xyzw):
            f.write(
                f'{t:.9e} {p[0]:.9e} {p[1]:.9e} {p[2]:.9e} '
                f'{q[0]:.9e} {q[1]:.9e} {q[2]:.9e} {q[3]:.9e}\n'
            )


def export_rpg_result_folder(
    result_dir,
    t_est,
    p_est,
    r_est_list,
    gt_ts,
    gt_p,
    gt_q_xyzw,
    align_type='se3',
    align_num_frames=-1,
):
    """
    Write stamped_groundtruth.txt, stamped_traj_estimate.txt, eval_cfg.yaml
    for rpg_trajectory_evaluation analyze_trajectory_single.py.
    """
    os.makedirs(result_dir, exist_ok=True)
    gt_path = os.path.join(result_dir, 'stamped_groundtruth.txt')
    est_path = os.path.join(result_dir, 'stamped_traj_estimate.txt')
    cfg_path = os.path.join(result_dir, 'eval_cfg.yaml')

    write_stamped_traj(gt_path, gt_ts, gt_p, gt_q_xyzw)
    q_est = np.array([to_quaternion(r) for r in r_est_list], dtype=float)
    write_stamped_traj(est_path, t_est, p_est, q_est)

    with open(cfg_path, 'w', encoding='utf-8') as f:
        f.write(f'align_type: {align_type}\n')
        f.write(f'align_num_frames: {align_num_frames}\n')


def print_ate_summary(metrics, prefix='ATE (SE(3)-aligned)'):
    """Console summary for report copy-paste."""
    print(f'\n--- {prefix} ---')
    print(f'RMSE ATE (translation): {metrics["rmse_ate"]:.4f} m')
    print(f'Mean / median / max:    {metrics["mean_ate"]:.4f} / '
          f'{metrics["median_ate"]:.4f} / {metrics["max_ate"]:.4f} m')
    print(f'Std (per-frame norm):   {metrics["std_ate"]:.4f} m')
    if 'rmse_axis_x' in metrics:
        print(
            'RMSE per axis (x, y, z) on aligned residuals: '
            f'{metrics["rmse_axis_x"]:.4f}, '
            f'{metrics["rmse_axis_y"]:.4f}, '
            f'{metrics["rmse_axis_z"]:.4f} m'
        )


def save_ate_figure(
    output_path,
    t_est,
    p_gt_interp,
    p_est_aligned,
    trans_errors,
    title='ATE after SE(3) alignment',
):
    """
    Figure similar to common VO tutorials: 3D aligned trajectories plus
    absolute translation error vs time.
    """
    import matplotlib.pyplot as plt

    p_gt = np.asarray(p_gt_interp, dtype=float)
    p_al = np.asarray(p_est_aligned, dtype=float)
    te = np.asarray(trans_errors, dtype=float)
    t = np.asarray(t_est, dtype=float).ravel()
    t0 = t[0] if len(t) else 0.0

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    fig = plt.figure(figsize=(10, 4.5))

    ax0 = fig.add_subplot(121, projection='3d')
    ax0.plot(
        p_al[:, 0],
        p_al[:, 1],
        p_al[:, 2],
        color='#0d47a1',
        linewidth=1.2,
        label='Estimate (aligned)',
    )
    ax0.plot(
        p_gt[:, 0],
        p_gt[:, 1],
        p_gt[:, 2],
        color='#e91e8c',
        linewidth=1.2,
        label='Ground truth',
    )
    ax0.set_xlabel('x (m)')
    ax0.set_ylabel('y (m)')
    ax0.set_zlabel('z (m)')
    ax0.set_title('Trajectory (SE(3) aligned)')
    ax0.legend(loc='upper right', fontsize=7)

    pts = np.vstack([p_al, p_gt])
    c = (pts.min(0) + pts.max(0)) * 0.5
    span = float(np.max(pts.max(0) - pts.min(0)))
    r = max(span * 0.5, 0.5)
    ax0.set_xlim(c[0] - r, c[0] + r)
    ax0.set_ylim(c[1] - r, c[1] + r)
    ax0.set_zlim(c[2] - r, c[2] + r)

    ax1 = fig.add_subplot(122)
    ax1.plot(t - t0, te, color='#333333', linewidth=1.0)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Translation error (m)')
    ax1.set_title('Absolute trajectory error')
    ax1.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
