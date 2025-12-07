import numpy as np
from scipy.spatial.transform import Rotation as R

class BasePoseEstimator:
    """
    Estimate base rotation R and translation t using SVD/Procrustes from
    correspondences between local foot positions and world foot positions.
    Public methods:
      - build_leg_chains(m): static model parsing (call once)
      - estimate(d, leg_order, contact_mask): run estimator at runtime
    """

    def __init__(self, model=None):
        # store model to build chains later
        self.leg_chains = {}
        if model is not None:
            self.build_leg_chains(model)

    @staticmethod
    def make_transform_from_pos_quat(pos, quat):
        #Make 4x4 homogeneous transform from MuJoCo pos (3,) and quat (w,x,y,z)
        pos = np.asarray(pos, dtype=np.float64)
        w, x, y, z = quat
        R3 = R.from_quat([x, y, z, w]).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R3
        T[:3, 3] = pos
        return T

    @staticmethod
    def rot_about_axis(axis, angle):
        #Return 4x4 homogeneous transform for rotation about axis by angle
        axis = np.asarray(axis, dtype=np.float64)
        if np.linalg.norm(axis) < 1e-12 or abs(angle) < 1e-12:
            return np.eye(4)
        R3 = R.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R3
        return T

    @staticmethod
    def estimate_rigid_transform(P, Q):
    #SVD-based rigid transform estimator.
    #Given P (N,3) in local(base) frame and Q (N,3) in world frame
    #return R (3x3) and t (3,) so that Q ≈ R @ P + t
        P = np.asarray(P, dtype=np.float64)
        Q = np.asarray(Q, dtype=np.float64)
        muP = P.mean(axis=0)
        muQ = Q.mean(axis=0)
        P0 = P - muP
        Q0 = Q - muQ
        H = P0.T @ Q0
        U, S, Vt = np.linalg.svd(H)
        Rm = Vt.T @ U.T
        if np.linalg.det(Rm) < 0: # Reflection fix
            Vt[-1, :] *= -1
            Rm = Vt.T @ U.T
        t = muQ - Rm @ muP
        return Rm, t

    @staticmethod
    def fk_chain(chain, joint_angles):
    #Forward-kinematics along a chain
    #chain: list of tuples (T_parent_to_joint, axis, T_joint_to_child)
    #joint_angles: list of angles (length = number of joint stages, final site stage angle=0)
    #returns 4x4 transform from base to foot.
        T = np.eye(4)
        for i, (T_parent_to_joint, axis, T_joint_to_child) in enumerate(chain):
            T = T @ T_parent_to_joint
            angle = joint_angles[i] if i < len(joint_angles) else 0.0
            T = T @ BasePoseEstimator.rot_about_axis(axis, angle)
            T = T @ T_joint_to_child
        return T

    #model parsing and chain builder
    def build_leg_chain_from_model(self, m, joint_names, site_name):
        """
        Build per-leg chain and return dict with keys:
           { 'qpos_indices': [...], 'chain': [...], 'site_id': int }
        """
        qpos_indices = []
        chain = []
        for jn in joint_names:
            try:
                jid = m.joint_name2id(jn.encode())
            except Exception:
                jid = m.joint_name2id(jn)
            qpos_indices.append(int(m.jnt_qposadr[jid]))
            child_body_id = int(m.jnt_bodyid[jid])
            try:
                body_pos = m.body_pos[child_body_id]
                body_quat = m.body_quat[child_body_id]
                T_parent_to_child = BasePoseEstimator.make_transform_from_pos_quat(body_pos, body_quat)
            except Exception:
                T_parent_to_child = np.eye(4)
            try:
                axis = np.array(m.jnt_axis[jid], dtype=np.float64)
            except Exception:
                axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            T_parent_to_joint = np.eye(4)
            T_joint_to_child = T_parent_to_child.copy()
            chain.append((T_parent_to_joint, axis, T_joint_to_child))

        try:
            sid = m.site_name2id(site_name.encode())
        except Exception:
            sid = m.site_name2id(site_name)
        try:
            site_pos = m.site_pos[sid]
            site_quat = m.site_quat[sid] if hasattr(m, "site_quat") else np.array([1.0,0.0,0.0,0.0])
            T_site = BasePoseEstimator.make_transform_from_pos_quat(site_pos, site_quat)
        except Exception:
            T_site = BasePoseEstimator.make_transform_from_pos_quat(np.array([-0.002, 0.0, -0.213]), np.array([1.0,0.0,0.0,0.0]))
        chain.append((np.eye(4), np.array([0.0,0.0,1.0], dtype=np.float64), T_site))
        return {"qpos_indices": qpos_indices, "chain": chain, "site_id": int(sid)}

    def build_leg_chains(self, m, legs, leg_order):
        for leg in leg_order:
            self.leg_chains[leg] = self.build_leg_chain_from_model(m, legs[leg], f"{leg}_foot")

    #runtime estimator 
    def estimate(self, d, leg_order=None, contact_mask=None):
        if leg_order is None:
            leg_order = list(self.leg_chains.keys())
        P_local = []
        Q_world = []
        # gather P_local (FK) and Q_world (d.site_xpos)
        for leg in leg_order:
            info = self.leg_chains[leg]
            qpos_idxs = info["qpos_indices"]
            # read joint angles from d.qpos (only mjData field we use for FK)
            joint_angles = [float(d.qpos[int(idx)]) for idx in qpos_idxs]
            # compute FK: transform base -> foot
            Tbf = BasePoseEstimator.fk_chain(info["chain"], joint_angles)
            P_local.append(Tbf[:3,3])
             #read global foot position from mjData sites
            Q_world.append(np.array(d.site_xpos[info["site_id"]].copy()))
        P_local = np.vstack(P_local)
        Q_world = np.vstack(Q_world)
        if contact_mask is not None:
            mask = np.asarray(contact_mask, dtype=bool)
            P_local = P_local[mask]
            Q_world = Q_world[mask]
        if P_local.shape[0] < 3:
            return None, None
        return BasePoseEstimator.estimate_rigid_transform(P_local, Q_world)
