import numpy as np
from scipy.spatial.transform import Rotation as R
from estimators.base_pose import BasePoseEstimator

class BaseVelocityEstimator:
    """
    Estimate base linear velocity xdot_b (in base frame) using only sensor data:
      - joint position sensors (d.sensordata entries)
      - joint velocity sensors (d.sensordata entries)
      - IMU gyro (omega_b) (d.sensordata entry)
    Implements Eq.(3) and Eq.(4) from the provided paper:
      xdot_l = -alpha_l * (J_e(q_l) * qdot_l - omega_b x p_l)
      xdot_b = mean_l_in_stance( xdot_l )

    Usage summary:
      builder = BasePoseEstimator(model)         # to reuse model-parsing
      builder.build_leg_chains(m, legs, leg_order)
      vel_est = BaseVelocityEstimator(builder)
      xdot_b, per_leg_xdot, stance_flags, debug = vel_est.estimate_from_sensors(
            d, jointpos_sids, jointvel_sids, gyro_sid, leg_order, leg_joint_sensor_idx
      )
    """

    def __init__(self, base_pose_builder: BasePoseEstimator = None):
        """
        base_pose_builder: optional BasePoseEstimator instance (recommended).
                           If provided, we reuse its build_leg_chain_from_model method
                           and its cached leg_chains.
        """
        self.builder = base_pose_builder
        self.leg_chains = {}
        if self.builder is not None:
            # copy reference to reuse chains if already created
            self.leg_chains = getattr(self.builder, "leg_chains", {})

    # If you prefer, we also expose the same static helper as in BasePoseEstimator
    @staticmethod
    def rot_about_axis_static(axis, angle):
        axis = np.asarray(axis, dtype=np.float64)
        if np.linalg.norm(axis) < 1e-12 or abs(angle) < 1e-12:
            return np.eye(4)
        R3 = R.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R3
        return T

    @staticmethod
    def fk_chain_with_joints(chain, joint_angles):
        """
        Returns:
          T_base_foot (4x4),
          origins: list of joint origin positions in base frame,
          axes: list of joint axes expressed in base frame
        Same semantics used in previous code.
        """
        T = np.eye(4)
        origins = []
        axes = []
        for i, (T_parent_to_joint, axis_local, T_joint_to_child) in enumerate(chain):
            T = T @ T_parent_to_joint
            o_j = T[:3, 3].copy()
            a_j = (T[:3, :3] @ axis_local.reshape(3)).copy()
            origins.append(o_j)
            axes.append(a_j)
            angle = joint_angles[i] if i < len(joint_angles) else 0.0
            T = T @ BaseVelocityEstimator.rot_about_axis_static(axis_local, angle)
            T = T @ T_joint_to_child
        return T, origins, axes

    @staticmethod
    def compute_leg_jacobian(p_local, origins, axes):
        n = len(axes)
        J = np.zeros((3, n))
        for j in range(n):
            J[:, j] = np.cross(axes[j], (p_local - origins[j]))
        return J

    # convenience: reuse builder method to create leg chains for this estimator
    def build_leg_chains(self, m, legs, leg_order):
        """
        Build leg chains using BasePoseEstimator's builder (avoids duplicating model parsing).
        legs: dict mapping leg -> list of joint_names (e.g. "FL": ["FL_hip_joint", ...])
        leg_order: list of leg names in chosen order
        """
        if self.builder is None:
            # make a small builder instance to reuse its method
            self.builder = BasePoseEstimator(model=None)
        # create and cache chains
        for leg in leg_order:
            self.leg_chains[leg] = self.builder.build_leg_chain_from_model(m, legs[leg], f"{leg}_foot")

    def estimate_from_sensors(
        self,
        d,
        jointpos_sids,
        jointvel_sids,
        gyro_sid,
        leg_order,
        leg_joint_sensor_idx,
        jdq_thresh=0.06,
        jointvel_thresh=0.6,
    ):
        """
        d: mujoco.MjData (we will only read d.sensordata here)
        jointpos_sids: list of 12 sensor ids for jointpos sensors (ordered)
        jointvel_sids: list of 12 sensor ids for jointvel sensors (ordered)
        gyro_sid: sensor id for gyro (3 elements expected in sensordata slot)
        leg_order: list of leg keys in same order used to create leg_chains
        leg_joint_sensor_idx: dict mapping leg -> indices into the 12-length sensor arrays
                              e.g. {"FL":[0,1,2], "FR":[3,4,5], ...}
        jdq_thresh, jointvel_thresh: stance detection thresholds (tunable)
        Returns:
          xdot_b (3,) estimated base linear velocity in base frame
          per_leg_xdot: list (len = n_legs) of per-leg xdot_l (3,) (zero if not stance)
          stance_flags: boolean list indicating which legs considered stance
          debug: dict with per-leg diagnostics for tuning
        """
        # --- read sensors (sensor-only rule) ---
        # joint pos sensors (12)
        q_sensors = np.array([float(d.sensordata[sid]) for sid in jointpos_sids], dtype=np.float64)
        # joint vel sensors (12)
        dq_sensors = np.array([float(d.sensordata[sid]) for sid in jointvel_sids], dtype=np.float64)

        # gyro (angular velocity in body frame). If sensor returns >3 values, take first 3.
        if gyro_sid is None:
            omega_b = np.zeros(3, dtype=np.float64)
        else:
            raw = np.array(d.sensordata[gyro_sid], dtype=np.float64)
            omega_b = raw.reshape(-1)[:3].copy()

        per_leg_xdot = []
        stance_flags = []
        debug = {"Jdq_norm": [], "dq_norm": [], "p_local_norm": [], "Jdq": [], "p_local": []}

        # iterate legs (must match leg_chains keys)
        for leg in leg_order:
            if leg not in self.leg_chains:
                raise KeyError(f"leg '{leg}' not built in leg_chains")
            chain_info = self.leg_chains[leg]
            chain = chain_info["chain"]

            # map to the 12-element sensor arrays
            sensor_idxs = leg_joint_sensor_idx[leg]
            q_leg = q_sensors[sensor_idxs]    # (3,)
            dq_leg = dq_sensors[sensor_idxs]  # (3,)

            # FK + joint origins & axes (all in base frame)
            Tbf, origins, axes = self.fk_chain_with_joints(chain, q_leg)
            p_local = Tbf[:3, 3]

            # Jacobian and predicted foot vel J * qdot
            J = self.compute_leg_jacobian(p_local, origins, axes)
            Jdq = J @ dq_leg

            # stance detection (sensor-only heuristic)
            v_pred_norm = np.linalg.norm(Jdq)
            joint_vel_norm = np.linalg.norm(dq_leg)
            is_stance = (v_pred_norm < jdq_thresh) and (joint_vel_norm < jointvel_thresh)

            # Eq.(3): xdot_l = - alpha_l * (Jdq - omega_b x p_local)
            omega_cross_p = np.cross(omega_b, p_local)
            alpha_l = 1.0 if is_stance else 0.0
            xdot_l = -alpha_l * (Jdq - omega_cross_p)

            per_leg_xdot.append(xdot_l)
            stance_flags.append(bool(is_stance))

            # debugging
            debug["Jdq_norm"].append(float(v_pred_norm))
            debug["dq_norm"].append(float(joint_vel_norm))
            debug["p_local_norm"].append(float(np.linalg.norm(p_local)))
            debug["Jdq"].append(Jdq.copy())
            debug["p_local"].append(p_local.copy())

        per_leg_xdot = np.vstack(per_leg_xdot) if len(per_leg_xdot) > 0 else np.zeros((0, 3))
        stance_flags = np.array(stance_flags, dtype=bool)
        n_stance = int(stance_flags.sum())

        if n_stance > 0:
            xdot_b = per_leg_xdot[stance_flags].mean(axis=0)
        else:
            xdot_b = np.zeros(3, dtype=np.float64)

        return xdot_b, per_leg_xdot, stance_flags, debug
