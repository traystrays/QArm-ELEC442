"""
Pick-and-place state machine shared by both controllers, free of ROS so it can be
tested in simulation. The ROS node (pick_manager.py) only feeds it joint readings,
detections and the start trigger, and sends out what it returns.

States
  IDLE -> TO_SURVEY -> ACQUIRE -> (PBVS) APPROACH -> GRASP_LINE ...
                               -> (IBVS) SERVO -> WRIST -> GRASP_LINE ...
  ... -> CLOSE -> LIFT -> TO_BIN -> RELEASE -> RETURN -> IDLE
  Any failure -> ABORT (open gripper, back to survey) -> IDLE

Approach convention (both controllers): the gripper moves the last `standoff` metres
along its own axis z4. PBVS computes that pre-grasp pose from the 3D estimate (needs the
hand-eye matrix); IBVS reaches it by matching the taught image goal (does not).
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .hand_eye import HandEye
from .ibvs import features_from_point, ibvs_qdot
from .ik import solve_ik
from .kinematics import approach_axis, tip_position, within_limits
from .motion import joint_path, line_path, standoff_pose, wrist_for_yaw


@dataclass
class PickConfig:
    control: str = 'pbvs'                       # 'pbvs' | 'ibvs'
    perception: str = 'A'                       # 'A' | 'B'
    dt: float = 1.0 / 30.0
    survey_pose: tuple = (0.0, -0.698, 1.222, 0.0)   # [0, -40, 70, 0] deg: camera looks down at the work area
    joint_speed: float = 0.5                    # rad/s for joint-space moves
    line_speed: float = 0.06                    # m/s for straight-line moves
    approach_speed: float = 0.04                # m/s PBVS approach towards the moving estimate
    standoff: float = 0.28                      # m along the gripper axis; camera ~0.46 m from the centre,
                                                # so even A's near-surface point stays beyond the 0.4 m depth limit
    lock_cam_dist: float = 0.48                 # PBVS: lock the target when the camera gets this close
    n_detect: int = 10                          # detections needed before moving
    buffer_len: int = 10                        # median over this many detections
    acquire_timeout: float = 5.0                # s
    lost_timeout: float = 0.5                   # s without a detection = lost
    still_tol: float = 0.003                    # rad: arm counts as still
    still_time: float = 0.3                     # s
    object_radius: float = 0.02                 # m: A sees the surface, the centre is this far behind it
    floor_z: float = 0.016                      # m: lowest tip command (server floor 0.011 + 5 mm margin)
    lift: float = 0.10                          # m
    close_time: float = 1.2                     # s
    release_time: float = 0.8                   # s
    bins: dict = field(default_factory=lambda: {'default': (0.10, 0.40, 0.20)})
    jaw_axis: str = 'y'                         # axis of frame {4} the jaws close along
    use_yaw: bool = True                        # turn the wrist to the object's yaw (B only gives yaw)
    ibvs_gain: float = 0.6
    ibvs_qdot_max: float = 0.25                 # rad/s
    ibvs_pix_tol: float = 3.0                   # px
    ibvs_z_tol: float = 0.005                   # m
    ibvs_settle: int = 10                       # frames inside tolerance
    ibvs_timeout: float = 25.0                  # s
    fx: float = 460.0                           # px, for the IBVS pixel tolerance (set from camera_info)


class PickCore:
    def __init__(self, cfg: PickConfig, hand_eye: HandEye = None, ibvs_goal=None):
        self.cfg = cfg
        self.he = hand_eye or HandEye()
        self.ibvs_goal = None if ibvs_goal is None else np.asarray(ibvs_goal, dtype=float)
        if self.ibvs_goal is None:
            self.ibvs_goal = pseudo_ibvs_goal(self.he, cfg.standoff, cfg.perception, cfg.object_radius)
        self.state = 'IDLE'
        self.phi_cmd = None
        self.phi_meas = None
        self.phi_hist = deque()                 # (t, phi) for the stillness test
        self.path = []
        self.timer = 0.0
        self.t = 0.0
        self.triggered = False
        self.base_buf = deque(maxlen=cfg.buffer_len)
        self.feat_buf = deque(maxlen=3)
        self.yaw_buf = deque(maxlen=cfg.buffer_len)
        self.label = 'default'
        self.last_det_t = -1e9
        self.settle = 0
        self.locked = None
        self.grasp_wrist = 0.0
        self.trial = None
        self.finished_trials = []
        self.events = []                         # (t, text) log lines for the node
        self.taught_goal = None
        self.feat_buf_teach = []
        self.teach_since = 0.0
        self.gripper = None

    # ------------------------------------------------------------------ inputs
    def trigger(self):
        self.triggered = True

    def park(self):
        """Move smoothly to the survey pose and stay there (for the perception test)."""
        if self.state != 'IDLE' or self.phi_cmd is None:
            return False
        path = joint_path(self.phi_cmd, self.cfg.survey_pose, self.cfg.joint_speed, self.cfg.dt)
        if path is None:
            return False
        self.path = path
        self._go('PARK')
        return True

    def teach(self, p_obj_base):
        """
        Teach the IBVS goal (plan Step 7): the object sits at p_obj_base (true base-frame
        grasp point, e.g. a taped mark measured by jogging the tip onto it). The arm goes to
        the pose that puts that point `standoff` along the gripper axis (FK only, no hand-eye
        matrix), waits until still, and records the median image features as the goal.
        """
        if self.state != 'IDLE' or self.phi_meas is None:
            self._log('teach ignored: not idle')
            return False
        sp = standoff_pose(p_obj_base, self.cfg.standoff, 0.0, np.asarray(self.cfg.survey_pose, dtype=float))
        if sp is None:
            self._log('teach: pose not reachable')
            return False
        self.path = joint_path(self.phi_cmd, self.cfg.survey_pose, self.cfg.joint_speed, self.cfg.dt) or []
        tail = joint_path(self.cfg.survey_pose, sp[0], self.cfg.joint_speed, self.cfg.dt)
        if tail is None:
            self._log('teach: pose outside joint limits')
            return False
        self.path += tail
        self.taught_goal = None
        self.gripper = 'open'
        self._go('TEACH_MOVE')
        return True

    def on_joints(self, t, phi):
        self.phi_meas = np.asarray(phi, dtype=float)
        if self.phi_cmd is None:
            self.phi_cmd = self.phi_meas.copy()
        self.phi_hist.append((t, self.phi_meas.copy()))
        while self.phi_hist and t - self.phi_hist[0][0] > self.cfg.still_time:
            self.phi_hist.popleft()

    def on_detection(self, t, det, phi_at_image, label='default'):
        """det: vision.Detection taken at image time t with arm pose phi_at_image."""
        if det is None or det.p_cam is None or phi_at_image is None:
            return
        self.last_det_t = t
        self.label = label
        self.base_buf.append(self.he.cam_to_base(det.p_cam, phi_at_image))
        self.feat_buf.append(features_from_point(det.p_cam))
        if np.isfinite(det.yaw):
            self.yaw_buf.append(det.yaw)

    # ------------------------------------------------------------------ helpers
    def _log(self, text):
        self.events.append((self.t, text))

    def _go(self, state):
        self._log(f'{self.state} -> {state}')
        self.state = state
        self.timer = 0.0

    def _still(self):
        if len(self.phi_hist) < 2 or self.phi_hist[-1][0] - self.phi_hist[0][0] < 0.8 * self.cfg.still_time:
            return False
        arr = np.array([p for _, p in self.phi_hist])
        return bool(np.max(arr.max(axis=0) - arr.min(axis=0)) < self.cfg.still_tol)

    def _fresh(self):
        return self.t - self.last_det_t <= self.cfg.lost_timeout

    def _target_base(self):
        return np.median(np.array(self.base_buf), axis=0)

    def _yaw(self):
        if not self.cfg.use_yaw or len(self.yaw_buf) == 0:
            return float('nan')
        y = np.array(self.yaw_buf)
        # median of an axis direction: average the doubled angle
        return float(0.5 * np.arctan2(np.median(np.sin(2 * y)), np.median(np.cos(2 * y))))

    def _grasp_point(self, p_est):
        """3D grasp point from the current estimate (A: surface point -> centre)."""
        p = np.array(p_est, dtype=float)
        if self.cfg.perception == 'A':
            cam = self.he.camera_pose(self.phi_meas)[:3, 3]
            away = p[:2] - cam[:2]
            p[:2] += self.cfg.object_radius * away / max(1e-9, np.linalg.norm(away))
        if p[2] < self.cfg.floor_z:
            p[2] = self.cfg.floor_z
        return p

    def _start_path(self, path, next_state, fail_reason):
        if path is None:
            self._abort(fail_reason)
            return False
        self.path = list(path)
        self._go(next_state)
        return True

    def _abort(self, reason):
        self._log(f'ABORT: {reason}')
        if self.trial is not None:
            self.trial['result'] = f'aborted: {reason}'
        self.gripper = 'open'
        path = joint_path(self.phi_cmd, self.cfg.survey_pose, self.cfg.joint_speed, self.cfg.dt)
        self.path = path or []
        self.state = 'ABORT'
        self.timer = 0.0

    def _finish_trial(self):
        if self.trial is not None:
            self.trial.setdefault('result', 'completed')
            self.trial['t_end'] = self.t
            self.finished_trials.append(self.trial)
            self.trial = None

    # ------------------------------------------------------------------ main loop
    def step(self, t):
        """
        Advance one control tick. Returns (phi_cmd or None, gripper 'open'/'close'/None).
        """
        self.t = t
        self.gripper = None
        if self.phi_meas is None:
            return None, None
        self.timer += self.cfg.dt
        c = self.cfg
        s = self.state

        if s == 'IDLE':
            if self.triggered:
                self.triggered = False
                self.trial = {'t_start': t, 'control': c.control, 'perception': c.perception}
                self.gripper = 'open'
                self._start_path(joint_path(self.phi_cmd, c.survey_pose, c.joint_speed, c.dt),
                                 'TO_SURVEY', 'survey pose outside joint limits')

        elif s in ('TO_SURVEY', 'GRASP_LINE', 'LIFT', 'TO_BIN', 'RETURN', 'ABORT', 'DESCEND_WRIST',
                   'TEACH_MOVE', 'TEACH_RETURN', 'PARK'):
            if self.path:
                self.phi_cmd = self.path.pop(0)
            elif s == 'TEACH_MOVE':
                self.feat_buf_teach = []
                self.teach_since = self.t
                self._go('TEACH_WAIT')
            elif s in ('TEACH_RETURN', 'PARK'):
                self._go('IDLE')
            elif s == 'TO_SURVEY':
                self.base_buf.clear(); self.feat_buf.clear(); self.yaw_buf.clear()
                self._go('ACQUIRE')
            elif s == 'DESCEND_WRIST':
                p_obj = self.locked
                path = line_path(self.phi_cmd, p_obj, self.grasp_wrist, c.line_speed, c.dt, c.floor_z)
                self._start_path(path, 'GRASP_LINE', 'grasp line not reachable')
            elif s == 'GRASP_LINE':
                self.gripper = 'close'
                if self.trial is not None:
                    self.trial['tip_at_close'] = tip_position(self.phi_cmd).tolist()
                self._go('CLOSE')
            elif s == 'LIFT':
                bin_p = np.array(c.bins.get(self.label, c.bins['default']), dtype=float)
                q_bin = solve_ik(bin_p, 0.0, np.asarray(c.survey_pose, dtype=float))
                if q_bin is None:
                    self._abort('bin position not reachable')
                else:
                    self._start_path(joint_path(self.phi_cmd, q_bin, c.joint_speed, c.dt), 'TO_BIN', 'bin')
            elif s == 'TO_BIN':
                self.gripper = 'open'
                self._go('RELEASE')
            elif s in ('RETURN', 'ABORT'):
                self.gripper = 'open'
                self._finish_trial()
                self._go('IDLE')

        elif s == 'ACQUIRE':
            if len(self.base_buf) >= c.n_detect and self._still() and self._fresh():
                if self.trial is not None:
                    self.trial['estimate_survey'] = self._target_base().tolist()
                self._go('APPROACH' if c.control == 'pbvs' else 'SERVO')
            elif self.timer > c.acquire_timeout:
                self._abort('no stable detection from the survey pose')

        elif s == 'APPROACH':                                    # PBVS
            if not self._fresh() and self.timer > c.lost_timeout:
                cam_d = np.linalg.norm(self.he.camera_pose(self.phi_cmd)[:3, 3] - self._target_base())
                if cam_d < c.lock_cam_dist + 0.08:
                    self._lock_pbvs('target lost close to lock distance')
                else:
                    self._abort('target lost during approach')
                return self._out()
            p_grasp = self._grasp_point(self._target_base())
            sp = standoff_pose(p_grasp, c.standoff, self.phi_cmd[3], self.phi_cmd)
            if sp is None:
                self._abort('pre-grasp pose not reachable')
                return self._out()
            _, p_pre = sp
            tip = tip_position(self.phi_cmd)
            d = p_pre - tip
            dist = np.linalg.norm(d)
            cam_d = np.linalg.norm(self.he.camera_pose(self.phi_cmd)[:3, 3] - p_grasp)
            if dist < 0.005 or cam_d < c.lock_cam_dist:
                self._lock_pbvs('reached' if dist < 0.005 else 'camera at lock distance')
                return self._out()
            stepv = d * min(1.0, c.approach_speed * c.dt / dist)
            q = solve_ik(tip + stepv, self.phi_cmd[3], self.phi_cmd)
            if q is None:
                self._abort('IK failed during approach')
            else:
                self.phi_cmd = q

        elif s == 'SERVO':                                       # IBVS
            if self.timer > c.ibvs_timeout:
                self._abort('IBVS did not converge')
                return self._out()
            if not self._fresh():
                if self.t - self.last_det_t > 2.0:
                    self._abort('target lost during servo')
                return self._out()                              # hold position
            sfeat = np.median(np.array(self.feat_buf), axis=0)
            qdot = ibvs_qdot(sfeat, self.ibvs_goal, self.phi_cmd, self.he.T_3_cam, c.ibvs_gain, c.ibvs_qdot_max)
            q = self.phi_cmd.copy()
            q[:3] += qdot * c.dt
            if not within_limits(q):
                self._abort('IBVS hit a joint limit')
                return self._out()
            self.phi_cmd = q
            e = sfeat - self.ibvs_goal
            pix = c.fx * np.hypot(e[0], e[1])
            self.settle = self.settle + 1 if (pix < c.ibvs_pix_tol and abs(e[2]) < c.ibvs_z_tol) else 0
            if self.settle >= c.ibvs_settle:
                self.settle = 0
                # The object is now `standoff` along the gripper axis (by construction of the goal)
                p_obj = tip_position(self.phi_cmd) + c.standoff * approach_axis(self.phi_cmd)
                if p_obj[2] < c.floor_z:
                    p_obj[2] = c.floor_z
                self.locked = p_obj
                if self.trial is not None:
                    self.trial['locked_grasp'] = p_obj.tolist()
                    self.trial['estimate_final'] = self._target_base().tolist() if self.base_buf else None
                self._prepare_descent()

        elif s == 'TEACH_WAIT':
            if self._still() and self._fresh() and self.feat_buf:
                self.feat_buf_teach.append(self.feat_buf[-1].copy())
            if len(self.feat_buf_teach) >= 2 * c.n_detect:
                self.taught_goal = np.median(np.array(self.feat_buf_teach), axis=0)
                self.ibvs_goal = self.taught_goal.copy()
                self._log(f'taught IBVS goal {np.round(self.taught_goal, 5)}')
                self.path = joint_path(self.phi_cmd, c.survey_pose, c.joint_speed, c.dt) or []
                self._go('TEACH_RETURN')
            elif self.timer > 3 * c.acquire_timeout:
                self._log('teach failed: no stable detection')
                self.path = joint_path(self.phi_cmd, c.survey_pose, c.joint_speed, c.dt) or []
                self._go('TEACH_RETURN')

        elif s == 'CLOSE':
            if self.timer >= c.close_time:
                p_up = tip_position(self.phi_cmd) + np.array([0.0, 0.0, c.lift])
                self._start_path(line_path(self.phi_cmd, p_up, self.phi_cmd[3], c.line_speed, c.dt, c.floor_z),
                                 'LIFT', 'lift not reachable')

        elif s == 'RELEASE':
            if self.timer >= c.release_time:
                self._start_path(joint_path(self.phi_cmd, c.survey_pose, c.joint_speed, c.dt),
                                 'RETURN', 'return path')

        return self._out()

    def _out(self):
        return (None if self.phi_cmd is None else self.phi_cmd.copy()), self.gripper

    def _lock_pbvs(self, why):
        p_grasp = self._grasp_point(self._target_base())
        self.locked = p_grasp
        self._log(f'PBVS lock ({why}) at {np.round(p_grasp, 4)}')
        if self.trial is not None:
            self.trial['locked_grasp'] = p_grasp.tolist()
            self.trial['estimate_final'] = self._target_base().tolist()
        # Finish at the exact pre-grasp pose, then turn the wrist, then go in
        sp = standoff_pose(p_grasp, self.cfg.standoff, self.phi_cmd[3], self.phi_cmd)
        if sp is None:
            self._abort('pre-grasp pose not reachable at lock')
            return
        path = line_path(self.phi_cmd, sp[1], self.phi_cmd[3], self.cfg.line_speed, self.cfg.dt, self.cfg.floor_z)
        if path is None:
            self._abort('path to pre-grasp not reachable')
            return
        self.path = path
        self._prepare_descent(after_path=True)

    def _prepare_descent(self, after_path=False):
        """Queue the wrist turn (for the object's yaw), then DESCEND_WRIST plans the grasp line."""
        q_ref = self.path[-1] if (after_path and self.path) else self.phi_cmd
        q_grasp = solve_ik(self.locked, q_ref[3], q_ref)
        self.grasp_wrist = wrist_for_yaw(q_grasp if q_grasp is not None else q_ref, self._yaw(), self.cfg.jaw_axis)
        if self.trial is not None:
            self.trial['wrist'] = self.grasp_wrist
        q_turn = np.array(q_ref, dtype=float)
        q_turn[3] = self.grasp_wrist
        turn = joint_path(q_ref, q_turn, self.cfg.joint_speed, self.cfg.dt) or []
        self.path = (self.path if after_path else []) + turn
        self._go('DESCEND_WRIST')


def pseudo_ibvs_goal(hand_eye, standoff, perception='A', object_radius=0.02):
    """
    IBVS goal (x*, y*, Z*) computed from the hand-eye matrix: the object `standoff` metres
    along the gripper axis. Used until a goal is taught on the real arm (teach_ibvs).
    A sees the surface facing the camera, so its goal point is object_radius nearer.
    """
    p = hand_eye.tip_to_cam([0.0, 0.0, standoff])
    if perception == 'A':
        p = p - object_radius * p / np.linalg.norm(p)
    return features_from_point(p)
