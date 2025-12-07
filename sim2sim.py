import time
import mujoco.viewer
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from estimators.base_pose import BasePoseEstimator
from estimators.base_velocity import BaseVelocityEstimator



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

def get_sensor_index(m, name):
    """
    Helper to map sensor name to sensor id (works with bytes/str API).
    We use this at initialization only.
    """
    try:
        return int(m.sensor_name2id(name.encode()))
    except Exception:
        return int(m.sensor_name2id(name))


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

    # Task 1 integration: build per-leg chains and init BasePoseEstimator
    # Purpose: create cached per-leg kinematic chains and estimator object.
    legs = {
        "FL": ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint"],
        "FR": ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"],
        "RL": ["RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"],
        "RR": ["RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"],
    }
    leg_order = ["FL", "FR", "RL", "RR"]

    # instantiate estimator and build chains (one-time)
    pose_est = BasePoseEstimator(model=m)
    pose_est.build_leg_chains(m, legs, leg_order)
    # End Task 1 init

    # Task 2 init: build/prepare BaseVelocityEstimator and sensor mappings
    # Purpose: initialize estimator that uses only d.sensordata at runtime.
    vel_est = BaseVelocityEstimator(base_pose_builder=pose_est)
    # Reuse the same leg_chains cached by pose_est (vel_est will reference them)
    vel_est.leg_chains = pose_est.leg_chains

    # Sensor names defined in your XML (must match exactly)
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

    # Map names -> sensor ids (this runs once; runtime uses d.sensordata only)
    jointpos_sids = [get_sensor_index(m, n) for n in jointpos_sensor_names]
    jointvel_sids = [get_sensor_index(m, n) for n in jointvel_sensor_names]
    # IMU gyro sensor name in your XML (expected "gyro")
    try:
        gyro_sid = get_sensor_index(m, "gyro")
    except Exception:
        gyro_sid = None

    # mapping leg -> indices within 12-length sensor arrays
    leg_joint_sensor_idx = {
        "FL": [0, 1, 2],
        "FR": [3, 4, 5],
        "RL": [6, 7, 8],
        "RR": [9, 10, 11]
    }
    # End Task 2 init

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

            obs_tensor = torch.from_numpy(obs).unsqueeze(0)
            action = policy(obs_tensor).detach().numpy().squeeze()
            action = isaac2mujoco(action)
            target_dof_pos = action * config["action_scale"] + default_angles

            # Task 1 runtime estimator call
            # Purpose: estimate base rotation R and translation t using FK local foot positions and world foot positions from d.site_xpos.
            contact_mask = [True, True, True, True]   # replace with real contact logic later
            R_est, t_est = pose_est.estimate(d, leg_order=leg_order, contact_mask=contact_mask)
            if R_est is not None:
                # compute residuals for debug
                P_local = []
                Q_world = []
                for leg in leg_order:
                    info = pose_est.leg_chains[leg]
                    joint_angles = [float(d.qpos[idx]) for idx in info["qpos_indices"]]
                    Tbf = pose_est.fk_chain(info["chain"], joint_angles)
                    P_local.append(Tbf[:3, 3])
                    Q_world.append(np.array(d.site_xpos[info["site_id"]].copy()))
                P_local = np.vstack(P_local)
                Q_world = np.vstack(Q_world)
                Q_pred = (R_est @ P_local.T).T + t_est
                residuals = np.linalg.norm(Q_world - Q_pred, axis=1)
                print(f"[Task1] residuals per foot (m): {residuals}, RMS: {np.sqrt(np.mean(residuals**2)):.6f}")
                try:
                    base_site_id = m.site_name2id(b"base")
                except Exception:
                    base_site_id = m.site_name2id("base")
                print(f"[Task1] t_est = {t_est}, base_site_truth = {d.site_xpos[base_site_id]}")
            else:
                print("[Task1] Not enough feet to estimate base pose (need >=3 contacting feet).")
            # End Task 1 runtime block

            # Task 2 runtime estimator call
            # Purpose: estimate base local linear velocity xdot_b using only d.sensordata (no d.qpos/d.qvel/d.contact).
            # Implements Eq(3) from the paper: xdot_l = -alpha_l * (J*qdot - omega x p)
            try:
                # Call BaseVelocityEstimator.estimate_from_sensors
                xdot_b, per_leg_xdot, stance_flags, debug = vel_est.estimate_from_sensors(
                    d=d,
                    jointpos_sids=jointpos_sids,
                    jointvel_sids=jointvel_sids,
                    gyro_sid=gyro_sid,
                    leg_order=leg_order,
                    leg_joint_sensor_idx=leg_joint_sensor_idx,
                    jdq_thresh=0.06,
                    jointvel_thresh=0.6
                )
                print(f"[Task2] stance_flags={stance_flags}, estimated xdot_b (base frame) = {xdot_b}")
                # debug printing
                print("[Task2] debug Jdq norms:", debug["Jdq_norm"])
            except Exception as e:
                # If sensordata not available / mapping failed, print error; estimator needs proper sensors in XML.
                print("[Task2] estimator error (sensor read/build):", e)
            # End Task 2 runtime block

        viewer.sync()
        time_until_next_step = m.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
