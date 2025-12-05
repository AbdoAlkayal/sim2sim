import time
import mujoco.viewer
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

# ---------------------------
# ADDED PART 1: FK & Estimator helpers
# Purpose: provide the linear-algebra utilities, FK evaluator, and SVD-based rigid transform estimator.
# These functions are used to compute foot positions in the base frame (FK) and compute R,t from correspondences.
# ---------------------------

def make_transform_from_pos_quat(pos, quat):
    """Make 4x4 homogeneous transform from MuJoCo pos (3,) and quat (w,x,y,z)."""
    pos = np.asarray(pos, dtype=np.float64)
    # assume MuJoCo ordering (w,x,y,z)
    w, x, y, z = quat
    # scipy expects (x,y,z,w)
    R3 = R.from_quat([x, y, z, w]).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R3
    T[:3, 3] = pos
    return T

def rot_about_axis(axis, angle):
    """Return 4x4 homogeneous transform for rotation about 'axis' by 'angle'."""
    axis = np.asarray(axis, dtype=np.float64)
    if np.linalg.norm(axis) < 1e-12 or abs(angle) < 1e-12:
        T = np.eye(4)
        return T
    R3 = R.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R3
    return T

def estimate_rigid_transform(P, Q):
    """
    SVD-based rigid transform estimator.
    Given P (N,3) in local(base) frame and Q (N,3) in world frame,
    return R (3x3) and t (3,) so that Q ≈ R @ P + t.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    assert P.shape == Q.shape and P.shape[1] == 3
    muP = P.mean(axis=0)
    muQ = Q.mean(axis=0)
    P0 = P - muP
    Q0 = Q - muQ
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    Rm = Vt.T @ U.T
    if np.linalg.det(Rm) < 0:
        # Reflection fix
        Vt[-1, :] *= -1
        Rm = Vt.T @ U.T
    t = muQ - Rm @ muP
    return Rm, t

def fk_chain(chain, joint_angles):
    """
    Forward-kinematics along a chain.
    chain: list of tuples (T_parent_to_joint, axis, T_joint_to_child)
    joint_angles: list of angles (length = number of joint stages; final site stage angle=0)
    returns 4x4 transform from base to foot.
    """
    T = np.eye(4)
    for i, (T_parent_to_joint, axis, T_joint_to_child) in enumerate(chain):
        T = T @ T_parent_to_joint
        angle = joint_angles[i] if i < len(joint_angles) else 0.0
        T = T @ rot_about_axis(axis, angle)
        T = T @ T_joint_to_child
    return T

# ---------------------------
# ADDED PART 2: Model-based kinematic-chain builder
# Purpose: initialize per-leg chains (fixed transforms & joint axes) and get qpos indices and site ids.
# This is run once after the MuJoCo model is loaded so FK uses cached static transforms only.
# ---------------------------

def build_leg_chain_from_model(m, joint_names, site_name):
    """
    Build a kinematic chain for a leg using model arrays where available.
    Returns: {'qpos_indices': [...], 'chain': [ (T_parent_to_joint, axis, T_joint_to_child), ... ] }
    """
    qpos_indices = []
    chain = []

    # For each joint (in hierarchical order), get qpos index and the child body fixed transform
    for jn in joint_names:
        # joint id and qpos address
        try:
            jid = m.joint_name2id(jn.encode())
        except Exception:
            jid = m.joint_name2id(jn)  # fallback if API uses str
        qpos_indices.append(int(m.jnt_qposadr[jid]))

        # child body id for this joint (MuJoCo stores child body id in jnt_bodyid)
        child_body_id = int(m.jnt_bodyid[jid])

        # Try to read fixed body pose from model arrays (body_pos/body_quat).
        # If these arrays don't exist in your binding, you may parse XML or hardcode offsets.
        try:
            body_pos = m.body_pos[child_body_id]   # (3,)
            body_quat = m.body_quat[child_body_id] # (4,) (w,x,y,z)
            T_parent_to_child = make_transform_from_pos_quat(body_pos, body_quat)
        except Exception:
            # Fallback: identity (if your binding lacks arrays). For go2 we know many bodies have pos in XML;
            # if fallback triggers, consider parsing XML or copying offsets manually.
            T_parent_to_child = np.eye(4)

        # joint axis (if available in model arrays)
        try:
            axis = np.array(m.jnt_axis[jid], dtype=np.float64)
        except Exception:
            # Default fallback axis (likely overwritten for actual joints)
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        # In many MuJoCo models, the joint frame equals child body origin:
        T_parent_to_joint = np.eye(4)
        T_joint_to_child = T_parent_to_child.copy()

        chain.append((T_parent_to_joint, axis, T_joint_to_child))

    # final site offset (foot) relative to last child body
    # try to read site offset from model arrays; fallback to typical go2 value
    try:
        sid = m.site_name2id(site_name.encode())
    except Exception:
        sid = m.site_name2id(site_name)
    try:
        site_pos = m.site_pos[sid]
        site_quat = m.site_quat[sid] if hasattr(m, "site_quat") else np.array([1.0, 0.0, 0.0, 0.0])
        T_site = make_transform_from_pos_quat(site_pos, site_quat)
    except Exception:
        # fallback to the offset seen in go2 XML: (-0.002, 0, -0.213)
        T_site = make_transform_from_pos_quat(np.array([-0.002, 0.0, -0.213]), np.array([1.0, 0.0, 0.0, 0.0]))

    # append the final site stage (no rotation; axis unused)
    chain.append((np.eye(4), np.array([0.0, 0.0, 1.0], dtype=np.float64), T_site))

    return {"qpos_indices": qpos_indices, "chain": chain, "site_id": int(sid)}

# ---------------------------
# ADDED PART 3: High-level estimator wrapper
# Purpose: read joint angles from mjData (allowed), compute per-leg FK (local feet),
# read global foot positions from d.site_xpos (world), and run SVD to get R,t.
# ---------------------------

def estimate_base_pose_from_feet(d, leg_chains, leg_order=None, contact_mask=None):
    """
    d: mujoco.MjData
    leg_chains: dict { leg_name : chain_info } as returned by build_leg_chain_from_model
    leg_order: list specifying the order of legs to use (if None use leg_chains.keys())
    contact_mask: optional boolean mask (len = number of legs) indicating which feet to include
    returns: R (3x3), t (3,) or (None, None) if not enough points
    """
    if leg_order is None:
        leg_order = list(leg_chains.keys())

    P_local = []
    Q_world = []
    site_ids = []
    # gather P_local (FK) and Q_world (d.site_xpos)
    for leg in leg_order:
        info = leg_chains[leg]
        qpos_idxs = info["qpos_indices"]
        # read joint angles from d.qpos (only mjData field we use for FK)
        joint_angles = [float(d.qpos[int(idx)]) for idx in qpos_idxs]
        # compute FK: transform base -> foot
        T_base_foot = fk_chain(info["chain"], joint_angles)
        p_local = T_base_foot[:3, 3]
        P_local.append(p_local)
        # read global foot position from mjData sites
        sid = info["site_id"]
        site_ids.append(sid)
        Q_world.append(np.array(d.site_xpos[sid].copy()))

    P_local = np.vstack(P_local)
    Q_world = np.vstack(Q_world)
    # apply contact mask if provided (you should only use feet in contact)
    if contact_mask is not None:
        mask = np.asarray(contact_mask, dtype=bool)
        if mask.sum() < 3:
            # not enough contacts to estimate pose robustly
            return None, None
        P_local = P_local[mask]
        Q_world = Q_world[mask]

    # need at least 3 points to solve transform
    if P_local.shape[0] < 3:
        return None, None

    R_est, t_est = estimate_rigid_transform(P_local, Q_world)
    return R_est, t_est

# ---------------------------
# ADDED PART 4: Second-task helpers (sensor mapping & Jacobian FK)
# Purpose: implement all helpers required by the second task:
#   - map sensors (jointpos, jointvel, gyro) to sensor indices,
#   - an FK routine that also returns joint origins and joint axes in base frame (used to compute Jacobian),
#   - routines to compute per-leg Jacobian and per-leg base-velocity measurement per Eq.(3).
# NOTE: These functions use only sensor outputs (d.sensordata) at runtime.
# ---------------------------

def get_sensor_index(m, name):
    """Return sensor id for a given sensor name (works with bytes or str API)."""
    try:
        return int(m.sensor_name2id(name.encode()))
    except Exception:
        return int(m.sensor_name2id(name))

def fk_chain_with_joints(chain, joint_angles):
    """
    Forward-kinematics that also returns joint origins and axes in base frame.
    chain: list of (T_parent_to_joint, axis_local, T_joint_to_child)
    joint_angles: list of joint angles (len = num joints)
    Returns:
      T_base_foot (4x4),
      origins: list of joint origin positions in base frame (length = num joints),
      axes: list of joint axes expressed in base frame (length = num joints)
    """
    T = np.eye(4)
    origins = []
    axes = []
    for i, (T_parent_to_joint, axis_local, T_joint_to_child) in enumerate(chain):
        T = T @ T_parent_to_joint
        # origin of current joint in base frame (before applying joint rotation)
        o_j = T[:3, 3].copy()
        a_j = (T[:3, :3] @ axis_local.reshape(3)).copy()  # axis rotated into base frame
        origins.append(o_j)
        axes.append(a_j)
        # rotate by joint angle
        angle = joint_angles[i] if i < len(joint_angles) else 0.0
        T = T @ rot_about_axis(axis_local, angle)
        T = T @ T_joint_to_child
    return T, origins, axes

def compute_leg_jacobian(p_local, origins, axes):
    """
    Compute analytic Jacobian for a revolute-chain foot:
    J[:,j] = a_j x (p - o_j)
    p_local: foot position in base frame
    origins: list of o_j in base frame
    axes: list of a_j in base frame
    Returns J (3 x n_joints)
    """
    n = len(axes)
    J = np.zeros((3, n))
    for j in range(n):
        J[:, j] = np.cross(axes[j], (p_local - origins[j]))
    return J

# ---------------------------
# END ADDED PART 4
# ---------------------------

def rotate_vector_by_quaternion(vector, quaternion):
    qw, qx, qy, qz = quaternion
    qx = -qx
    qy = -qy
    qz = -qz
    qq = np.array([
        [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2]
    ])
    return np.dot(qq, vector)


def get_gravity_orientation(quaternion):
    qw, qx, qy, qz = quaternion
    gravity_orientation = np.zeros(3)
    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)
    return gravity_orientation


def joint_torque(action, joint_pos_rel, joint_vel_rel):
    def clip_effort(effort, joint_vel, saturation_effort=23.5, effort_limit=23.5, velocity_limit=30.0):
        max_effort = saturation_effort * (1.0 - joint_vel / velocity_limit)
        max_effort = np.clip(max_effort, min=0.0, max=effort_limit)
        min_effort = saturation_effort * (-1.0 - joint_vel / velocity_limit)
        min_effort = np.clip(min_effort, min=-effort_limit, max=0.0)
        return np.clip(effort, min=min_effort, max=max_effort)

    def compute(target_joint_pos, joint_pos, joint_vel, stiffness=50.0, damping=0.5):
        error_pos = target_joint_pos - joint_pos
        error_vel = -joint_vel
        computed_effort = stiffness * error_pos + damping * error_vel
        return clip_effort(computed_effort, joint_vel)

    return compute(action, joint_pos_rel, joint_vel_rel)


def pd_control(target_q, q, kp, target_dq, dq, kd):
    return joint_torque(target_q, q, dq)


def isaac2mujoco(inputs):
    return inputs.reshape([3, 4]).T.flatten()


def mujoco2isaac(inputs):
    return inputs.reshape([4, 3]).T.flatten()


if __name__ == "__main__":
    config = {
        "policy_path": "./policy.pt",
        "xml_path": "./robots/go2/scene.xml",
        "simulation_duration": 3000,
        "simulation_dt": 0.002,
        "control_decimation": 10,
        "kps": 50.0,
        "kds": 0.1,
        "default_angles": [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5],
        "ang_vel_scale": 1.0,
        "dof_pos_scale": 1.0,
        "dof_vel_scale": 1.0,
        "action_scale": 0.2,
        "cmd_scale": 1.0,
        "num_actions": 12,
        "num_obs": 48,
        "cmd_init": [1.5, 0.0, 0.0]
    }

    policy_path = config["policy_path"]
    xml_path = config["xml_path"]

    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = config["simulation_dt"]

    # ---------------------------
    # ADDED PART 5: Build leg_chains and foot site ids (one-time initialization)
    # Purpose: For each leg (FL,FR,RL,RR) create cached kinematic chain + qpos indices + site id.
    # This avoids parsing XML or model arrays repeatedly during the loop.
    # ---------------------------
    legs = {
        "FL": ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint"],
        "FR": ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"],
        "RL": ["RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"],
        "RR": ["RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"],
    }
    leg_chains = {}
    leg_order = ["FL", "FR", "RL", "RR"]
    for leg in leg_order:
        site_name = f"{leg}_foot"
        leg_chains[leg] = build_leg_chain_from_model(m, legs[leg], site_name)
    # ---------------------------
    # END ADDED PART 5
    # ---------------------------

    # ---------------------------
    # ADDED PART 6: Second-task sensor mapping initialization
    # Purpose: map sensor names to sensor indices so we can read joint position & velocity sensors and IMU gyro
    # at runtime using only d.sensordata (sensor-only rule).
    # ---------------------------
    jointpos_sensor_names = [
        "abduction_front_left_pos", "hip_front_left_pos", "knee_front_left_pos",
        "abduction_front_right_pos", "hip_front_right_pos", "knee_front_right_pos",
        "abduction_hind_left_pos", "hip_hind_left_pos", "knee_hind_left_pos",
        "abduction_hind_right_pos", "hip_hind_right_pos", "knee_hind_right_pos"
    ]
    jointvel_sensor_names = [
        "abduction_front_left_vel", "hip_front_left_vel", "knee_front_left_vel",
        "abduction_front_right_vel", "hip_front_right_vel", "knee_front_right_vel",
        "abduction_hind_left_vel", "hip_hind_left_vel", "knee_hind_left_vel",
        "abduction_hind_right_vel", "hip_hind_right_vel", "knee_hind_right_vel"
    ]
    # get sensor ids; these sensor names are defined in your go2 XML
    jointpos_sids = [get_sensor_index(m, n) for n in jointpos_sensor_names]
    jointvel_sids = [get_sensor_index(m, n) for n in jointvel_sensor_names]
    # IMU gyro sensor name in your XML is "gyro"
    try:
        gyro_sid = get_sensor_index(m, "gyro")
    except Exception:
        gyro_sid = None
    # mapping leg -> sensor indices within the 12-length sensor arrays
    leg_joint_sensor_idx = {
        "FL": [0, 1, 2],
        "FR": [3, 4, 5],
        "RL": [6, 7, 8],
        "RR": [9, 10, 11]
    }
    # ---------------------------
    # END ADDED PART 6
    # ---------------------------

    viewer = mujoco.viewer.launch_passive(m, d)
    policy = torch.jit.load(policy_path)

    default_angles = np.array(config["default_angles"], dtype=np.float32)
    num_actions = config["num_actions"]
    num_obs = config["num_obs"]

    action = np.zeros(num_actions, dtype=np.float32)
    target_dof_pos = default_angles.copy()
    obs = np.zeros(num_obs, dtype=np.float32)
    cmd = np.array(config["cmd_init"], dtype=np.float32)

    counter = 0
    start = time.time()

    while viewer.is_running() and time.time() - start < config["simulation_duration"]:
        step_start = time.time()

        tau = pd_control(target_dof_pos, d.qpos[7:], config["kps"], np.zeros_like(config["kds"]), d.qvel[6:], config["kds"])
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)

        counter += 1
        if counter % config["control_decimation"] == 0:
            qj = d.qpos[7:]
            dqj = d.qvel[6:]
            quat = d.qpos[3:7]
            omega = d.qvel[3:6]

            qj = (qj - default_angles) * config["dof_pos_scale"]
            dqj = dqj * config["dof_vel_scale"]
            gravity_orientation = get_gravity_orientation(quat)
            omega = omega * config["ang_vel_scale"]

            obs[:3] = rotate_vector_by_quaternion(d.qvel[:3], quat)
            obs[3:6] = d.qvel[3:6]
            obs[6:9] = gravity_orientation
            obs[9:12] = cmd
            obs[12:12+num_actions] = mujoco2isaac(qj)
            obs[12+num_actions:12+2*num_actions] = mujoco2isaac(dqj)
            obs[12+2*num_actions:12+3*num_actions] = mujoco2isaac(action)

            # ---------------------------
            # ADDED PART 7: RUN THE POLICY (like before) but wrapped in no_grad for efficiency
            # Purpose: compute the next action from the policy using current observation vector.
            # ---------------------------
            with torch.no_grad():
                obs_tensor = torch.from_numpy(obs).unsqueeze(0).float()
                action = policy(obs_tensor).detach().numpy().squeeze()
            action = isaac2mujoco(action)
            target_dof_pos = action * config["action_scale"] + default_angles
            # ---------------------------
            # END ADDED PART 7
            # ---------------------------

            # ---------------------------
            # ADDED PART 8: First-task base pose estimator (unchanged)
            # Purpose: compute the base rotation (R) and translation (t) in world frame
            # using (1) local foot positions from FK (only using d.qpos joint angles inside FK),
            # and (2) global foot positions read from d.site_xpos (world).
            # ---------------------------
            contact_mask = [True, True, True, True]  # TODO: replace with real contact test to ignore swinging feet
            R_est, t_est = estimate_base_pose_from_feet(d, leg_chains, leg_order=leg_order, contact_mask=contact_mask)
            if R_est is not None:
                P_local = []
                Q_world = []
                for leg in leg_order:
                    info = leg_chains[leg]
                    joint_angles = [float(d.qpos[idx]) for idx in info["qpos_indices"]]
                    Tbf = fk_chain(info["chain"], joint_angles)
                    P_local.append(Tbf[:3, 3])
                    Q_world.append(np.array(d.site_xpos[info["site_id"]].copy()))
                P_local = np.vstack(P_local)
                Q_world = np.vstack(Q_world)
                Q_pred = (R_est @ P_local.T).T + t_est
                residuals = np.linalg.norm(Q_world - Q_pred, axis=1)
                print(f"[Estimator] residuals per foot (m): {residuals}, RMS: {np.sqrt(np.mean(residuals**2)):.6f}")
                try:
                    base_site_id = m.site_name2id(b"base")
                except Exception:
                    base_site_id = m.site_name2id("base")
                print(f"[Estimator] t_est = {t_est}, base_site_truth = {d.site_xpos[base_site_id]}")
            else:
                print("[Estimator] Not enough feet to estimate base pose (need >=3 contacting feet).")
            # ---------------------------
            # END ADDED PART 8
            # ---------------------------

            # ---------------------------
            # ADDED PART 9: Second-task implementation (runtime)
            # Purpose: estimate the robot local linear velocity xdot_b from joint-velocity sensors and IMU gyro,
            # using Eq.(3) and Eq.(4) in the paper:
            #   xdot_l = -alpha_l * (J_e(q_l) * qdot_l - omega_b x p_l)
            #   xdot_b = mean over stance legs of xdot_l
            # Constraints: use only sensor outputs (d.sensordata); do not access d.qpos/d.qvel/d.contact here.
            # ---------------------------
            # 1) Read joint position sensors and joint velocity sensors (sensor-only)
            try:
                q_sensors = np.array([float(d.sensordata[sid]) for sid in jointpos_sids])   # 12 joint positions
                dq_sensors = np.array([float(d.sensordata[sid]) for sid in jointvel_sids])  # 12 joint velocities
            except Exception as e:
                # If sensor arrays are not present in this mujoco binding, we cannot run second task.
                print("[SecondTask] Error reading sensordata:", e)
                q_sensors = np.zeros(12)
                dq_sensors = np.zeros(12)

            # 2) Read IMU gyro (angular velocity in body frame) from sensor
            if gyro_sid is not None:
                try:
                    omega_b = np.array(d.sensordata[gyro_sid], dtype=np.float64).reshape(3,)
                except Exception:
                    # fallback to zero if sensor read fails
                    omega_b = np.zeros(3)
            else:
                omega_b = np.zeros(3)

            # 3) For each leg compute p_local via FK (using q_sensors), joints' origins & axes, Jacobian, J*dq
            per_leg_xdot = []
            stance_flags = []
            # sensor-only heuristic thresholds (tunable)
            JDQ_VEL_THRESH = 0.06   # m/s predicted foot velocity threshold to consider as stance (small -> stance)
            JOINT_VEL_THRESH = 0.6  # rad/s joint velocity threshold to consider as swinging if large
            for i, leg in enumerate(leg_order):
                sensor_idxs = leg_joint_sensor_idx[leg]
                # joint positions and joint velocities for this leg from sensors
                q_leg = q_sensors[sensor_idxs]    # shape (3,)
                dq_leg = dq_sensors[sensor_idxs]  # shape (3,)

                # compute FK + joint origins & axes (all expressed in base frame)
                info = leg_chains[leg]
                Tbf, origins, axes = fk_chain_with_joints(info["chain"], q_leg)
                p_local = Tbf[:3, 3]   # foot position in base frame

                # Jacobian (3x3)
                J = compute_leg_jacobian(p_local, origins, axes)
                Jdq = J @ dq_leg  # predicted foot velocity in base frame (3,)

                # stance detection heuristic (sensor-only):
                # if predicted foot speed is small and joint velocities are small => stance (alpha=1)
                v_pred_norm = np.linalg.norm(Jdq)
                joint_vel_norm = np.linalg.norm(dq_leg)
                is_stance = (v_pred_norm < JDQ_VEL_THRESH) and (joint_vel_norm < JOINT_VEL_THRESH)
                # record for averaging
                stance_flags.append(is_stance)

                # compute omega x p_local
                omega_cross_p = np.cross(omega_b, p_local)

                # Eq.(3): per-leg base-velocity measurement (in base frame)
                alpha_l = 1.0 if is_stance else 0.0
                xdot_l = - alpha_l * (Jdq - omega_cross_p)
                per_leg_xdot.append(xdot_l)

            # 4) Average per Eq.(4) across stance legs
            per_leg_xdot = np.array(per_leg_xdot)
            stance_flags = np.array(stance_flags, dtype=bool)
            n_stance = stance_flags.sum()
            if n_stance > 0:
                xdot_b = per_leg_xdot[stance_flags].mean(axis=0)
                print(f"[SecondTask] stance_flags={stance_flags}, estimated xdot_b (base frame) = {xdot_b}")
            else:
                xdot_b = np.zeros(3)
                print("[SecondTask] no stance legs detected; xdot_b set to zero.")

            # Optional: print per-leg diagnostics
            # print per-leg predicted foot vel norms and J*dq for debugging
            debug_info = []
            for i, leg in enumerate(leg_order):
                info = leg_chains[leg]
                sensor_idxs = leg_joint_sensor_idx[leg]
                q_leg = q_sensors[sensor_idxs]
                dq_leg = dq_sensors[sensor_idxs]
                Tbf, origins, axes = fk_chain_with_joints(info["chain"], q_leg)
                p_local = Tbf[:3,3]
                J = compute_leg_jacobian(p_local, origins, axes)
                Jdq = J @ dq_leg
                debug_info.append((leg, float(np.linalg.norm(Jdq)), float(np.linalg.norm(dq_leg)), float(np.linalg.norm(p_local))))
            print("[SecondTask] per-leg (leg, |Jdq|, |dq|, |p_local|):", debug_info)
            # ---------------------------
            # END ADDED PART 9
            # ---------------------------

        viewer.sync()
        time_until_next_step = m.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
