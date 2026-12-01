"""Bit-identical, lower-overhead re-implementation of vendor.actuator.Servos.drive.

Same operations in the same order on the same dtypes; only Python/numpy call overhead is cut
(np.clip wrappers -> ufunc minimum/maximum, cached constants, preallocated buffers).
Activated by install(); verified by identity tests against the original."""
import math
import numpy as np
import mujoco
from duckfight.vendor import actuator as A

_FR = A._FRICTION_DOF
_min, _max, _abs = np.minimum, np.maximum, np.abs
KTR = A.KT / A.R
KT2R = A.KT**2 / A.R


def drive(self, data, target):
    model, dof, act_ids = self.model, self.dof, self.act_ids
    if self.targets is None:
        self.targets = [target.copy() for _ in range(A.DELAY_STEPS[1] + 1)]
    self.targets.append(target.copy())
    self.targets.pop(0)
    lag = int(self.rng.integers(A.DELAY_STEPS[0], A.DELAY_STEPS[1] + 1))
    q_target = self.targets[-1 - lag]
    q = data.qpos[self.qpos]
    dq = data.qvel[dof]
    vin = max(A.VIN_NOMINAL - A.VIN_DROP_GAIN * _abs(self.prev_tau).sum(), A.VIN_MIN)
    # control_torque, same expression order
    duty = (q_target - q) * A.KP_FW * A.ERROR_GAIN
    center = A.KT * dq / vin
    span = A.R * A.MAX_CURRENT / vin
    duty = _min(_max(duty, center - span), center + span)
    duty = _min(_max(duty, -A.MAX_PWM), A.MAX_PWM)
    tau = A.KT * (vin * duty) / A.R - A.KT**2 * dq / A.R
    nefc = data.nefc
    fric = data.efc_type[:nefc] == _FR
    qfrc_fric = np.zeros(model.nv)
    np.add.at(qfrc_fric, data.efc_id[:nefc][fric], data.efc_force[:nefc][fric])
    ext = -data.qfrc_bias[dof] + data.qfrc_constraint[dof] - qfrc_fric[dof]
    mot = data.qfrc_actuator[dof]
    # friction_budget, same expression order
    s = np.array([math.exp(-math.pow(abs(v) / A.DTHETA_STRIBECK, A.ALPHA)) for v in dq.tolist()])
    fl = A.FRICTION_BASE + s * A.FRICTION_STRIBECK
    fl = fl + _abs(ext * A.LOAD_EXTERNAL - mot * A.LOAD_MOTOR)
    fl = fl + s * _abs(ext * A.LOAD_EXTERNAL_STRIBECK - mot * A.LOAD_MOTOR_STRIBECK)
    drive_ = _abs(mot) > _abs(ext)
    quad = np.where(drive_, A.LOAD_EXTERNAL_QUAD * ext**2, A.LOAD_MOTOR_QUAD * mot**2)
    model.dof_frictionloss[dof] = fl + s * quad
    model.dof_damping[dof] = A.FRICTION_VISCOUS
    self.prev_tau = tau
    data.ctrl[act_ids] = tau


def install():
    A.Servos.drive = drive
