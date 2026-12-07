"""Labwork 3 - velocity control of the UFACTORY Lite 6 along a circle, as a ROS 2 node.

THIS IS THE ONLY FILE YOU EDIT IN LABWORK 3.

Implement the following, replacing every ``raise NotImplementedError``:

    Part A - the task
        circle_reference(t, c, r, alpha_dot)      desired pose and velocity at time t

    Part B - the control
        jacobian(q)                               the 6x6 Jacobian of {6} in {0}
        open_loop_step(q, V_d)                    joint velocities, open loop
        closed_loop_step(q, T_d, V_d, kp)         joint velocities, closed loop
        VelocityNode                              the node that moves the arm

    The constants KP, DT, QDOT_MAX and SIGMA_MIN below are chosen by the group
    (Part B and analysis E.2).

Run the node with ``ros2 run lite6_velocity vel_node`` (in Gazebo add
``--ros-args -p use_sim_time:=true``).

``pose_error``, ``rotation_vector``, ``load_circle``, ``JOINT_NAMES``,
``TRAJECTORY_TOPIC`` and ``main`` below are PROVIDED: already implemented, do
not edit them.

Keep the function and class names, arguments and return types exactly as they
are: the instructor's grader uses them by name.

Conventions - those of Labworks 1 and 2:

    * Frame {0} coincides with the ROS frame ``link_base``; frame {6} with
      ``link_eef``.
    * Joint angles in RADIANS, in the controller's convention, as published on
      /joint_states; joint velocities in rad/s.
    * Lengths in METRES, linear velocities in m/s, angular velocities in rad/s,
      time in seconds.

Allowed imports: ``numpy`` and ``math`` for the maths; ``forward_kinematics``
from your own Labwork 1 and ``inverse_kinematics`` and ``select_solution``
from your own Labwork 2 (already imported below); and, for the node,
``rclpy``, ``sensor_msgs``, ``geometry_msgs``, ``std_msgs``,
``trajectory_msgs`` and ``builtin_interfaces`` (already imported below).
Nothing else - no MoveIt, no kinematics library, no URDF parser, no tf.
"""

import math
import os

import numpy as np

from lite6_kinematics.forward_kinematics import forward_kinematics
from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution

try:
    import rclpy
    from builtin_interfaces.msg import Duration
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
except ImportError:         # the maths also runs without ROS
    rclpy = None
    Node = object

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
BASE_FRAME = 'link_base'
TRAJECTORY_TOPIC = '/lite6_traj_controller/joint_trajectory'

# --- chosen by the group (Part B, analysis E.2): replace each None ------------
KP = 5.0                # 1/s   gain of the closed loop
DT = 0.05               # s     control period
QDOT_MAX = 0.8          # rad/s largest joint velocity the node may command (< 0.94 rad/s = 54 deg/s, reduced mode)
SIGMA_MIN = 0.05        # smallest singular value of J below which the node stops


# =============================================================================
# PROVIDED - do not edit
# =============================================================================
def rotation_vector(R) -> np.ndarray:
    """Rotation vector phi(R) = theta * u of a 3x3 rotation matrix.

    u is the unit axis of the rotation and theta in [0, pi] its angle, so the
    result has norm theta; the zero vector for the identity. Expressed in the
    frame in which R is expressed.
    """
    R = np.asarray(R, dtype=float)
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)                   # sin(theta)
    c = 0.5 * (np.trace(R) - 1.0)           # cos(theta)
    theta = math.atan2(s, c)
    if s > 1e-6 or (s > 0.0 and c > 0.0):
        return (theta / s) * v
    if c > 0.0:                             # R is the identity
        return v
    M = 0.5 * (R + np.eye(3))               # theta = pi: R = 2 u u^T - I
    i = int(np.argmax(np.diag(M)))
    u = M[:, i] / math.sqrt(M[i, i])
    return math.pi * u


def pose_error(T_c, T_d) -> np.ndarray:
    """Error between a current pose T_c and a desired pose T_d, both (4, 4) in {0}.

    Returns the (6,) array [p_d - p_c ; phi(R_d R_c^T)]: the vector from the
    current to the desired position (m), then the rotation vector (rad) of the
    rotation that takes the current orientation to the desired one, expressed
    in {0}.
    """
    T_c = np.asarray(T_c, dtype=float)
    T_d = np.asarray(T_d, dtype=float)
    e = np.zeros(6)
    e[:3] = T_d[:3, 3] - T_c[:3, 3]
    e[3:] = rotation_vector(T_d[:3, :3] @ T_c[:3, :3].T)
    return e


def load_circle(name):
    """(c, r) of circle ``name`` in config/lw3_circles.yaml: centre (3,) in m, radius in m."""
    import yaml
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('lite6_velocity'), 'config', 'lw3_circles.yaml')
    except Exception:       # outside ROS: the source tree
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'config', 'lw3_circles.yaml')
    with open(path) as f:
        circles = yaml.safe_load(f)['circles']
    if name not in circles:
        raise KeyError(f'circle {name!r} is not in {path}: {sorted(circles)}')
    return np.asarray(circles[name]['center'], dtype=float), float(circles[name]['radius'])


# =============================================================================
# Part A - the task
# =============================================================================
def circle_reference(t, c, r, alpha_dot):
    """Desired pose and velocity of {6} at time t on the circle of Part A.

    Args:
        t:         time since the start of the circle (s).
        c:         (3,) centre of the circle in {0} (m).
        r:         radius (m).
        alpha_dot: angular rate of the point on the circle (rad/s).

    Returns:
        (T_d, V_d): T_d the (4, 4) desired pose of {6} in {0}; V_d the (6,)
        desired velocity [v; w] in {0}: v (m/s) the linear velocity of the
        origin of {6}, w (rad/s) its angular velocity.
    """
    c = np.asarray(c, dtype=float)
    alpha = alpha_dot * t
    T_d = np.eye(4)
    T_d[:3, :3] = np.array([[1.0, 0.0, 0.0],
                            [0.0, -1.0, 0.0],
                            [0.0, 0.0, -1.0]])      # roll pi, pitch 0, yaw 0
    T_d[:3, 3] = c + r * np.array([math.cos(alpha), math.sin(alpha), 0.0])
    V_d = np.zeros(6)
    V_d[:3] = r * alpha_dot * np.array([-math.sin(alpha), math.cos(alpha), 0.0])
    # V_d[3:] = 0: orientacao constante
    return T_d, V_d


# =============================================================================
# Part B - the control
# =============================================================================
def jacobian(q) -> np.ndarray:
    """The Jacobian J(q) of {6}, expressed in {0}.

    Args:
        q: six joint angles (rad), order joint1..joint6.

    Returns:
        (6, 6) array J such that, for the joint velocities dq (rad/s),
        [v; w] = J(q) @ dq, where v (rows 0-2) is the linear velocity (m/s) of
        the origin of {6} and w (rows 3-5) its angular velocity (rad/s), both
        expressed in {0}. How J is obtained is the group's choice.
    """
    # Jacobiano geometrico a partir dos referenciais da FK do LW1 (DH modificada):
    # a junta i roda em torno do eixo Z do referencial {i}, cuja origem e o_i.
    frames = forward_kinematics(q, all_frames=True)   # [0_0T, 0_1T, ..., 0_6T]
    p_e = frames[6][:3, 3]                             # origem de {6} em {0}
    J = np.zeros((6, 6))
    for i in range(6):
        z_i = frames[i + 1][:3, 2]                     # eixo da junta i+1 em {0}
        o_i = frames[i + 1][:3, 3]                     # origem de {i+1} em {0}
        J[:3, i] = np.cross(z_i, p_e - o_i)            # parte linear
        J[3:, i] = z_i                                 # parte angular
    return J


def _inv3(M):
    """Inversa analitica de uma matriz 3x3: as linhas da inversa sao b x c, c x a, a x b
    (a, b, c as colunas de M), a dividir pelo produto triplo a . (b x c) = det(M)."""
    a, b, c = M[:, 0], M[:, 1], M[:, 2]
    bc = np.cross(b, c)
    det = float(a @ bc)
    return np.array([bc, np.cross(c, a), np.cross(a, b)]) / det


def _inverse_velocity(q, V):
    """dq = J(q)^-1 V em forma fechada, aproveitando o punho esferico (eixos 4, 5, 6 concorrentes).

    Com o centro do punho p_w (origem de {4} = origem de {5}), v_w = v - w x (p_6 - p_w) so depende
    de dq1..dq3:  v_w = A dq_{1:3}, com A = [z_i x (p_w - o_i)]_{i=1..3}  ->  dq_{1:3} = A^-1 v_w.
    A orientacao fecha o resto:  w = [z1 z2 z3] dq_{1:3} + [z4 z5 z6] dq_{4:6}.
    """
    V = np.asarray(V, dtype=float)
    frames = forward_kinematics(q, all_frames=True)
    z = [frames[i + 1][:3, 2] for i in range(6)]
    o = [frames[i + 1][:3, 3] for i in range(6)]
    p_w, p_e = o[3], o[5]
    v, w = V[:3], V[3:]
    v_w = v - np.cross(w, p_e - p_w)
    A = np.array([np.cross(z[i], p_w - o[i]) for i in range(3)]).T
    dq123 = _inv3(A) @ v_w
    Z123 = np.array(z[:3]).T
    Z456 = np.array(z[3:]).T
    dq456 = _inv3(Z456) @ (w - Z123 @ dq123)
    return np.concatenate([dq123, dq456])


def open_loop_step(q, V_d) -> np.ndarray:
    """Joint velocities of the open-loop law of Part B.

    Args:
        q:   six joint angles (rad), the current configuration.
        V_d: (6,) desired velocity [v; w] in {0} (m/s, rad/s).

    Returns:
        (6,) joint velocities (rad/s).
    """
    return _inverse_velocity(q, V_d)


def closed_loop_step(q, T_d, V_d, kp) -> np.ndarray:
    """Joint velocities of the closed-loop law of Part B.

    Args:
        q:   six joint angles (rad), the current configuration.
        T_d: (4, 4) desired pose of {6} in {0}.
        V_d: (6,) desired velocity [v; w] in {0} (m/s, rad/s).
        kp:  gain (1/s).

    Returns:
        (6,) joint velocities (rad/s). The error is pose_error(), which is
        provided.
    """
    e = pose_error(forward_kinematics(q), T_d)
    V = np.asarray(V_d, dtype=float) + kp * e
    return _inverse_velocity(q, V)


def _quaternion_from_matrix(R):
    """Quaternion (x, y, z, w) de uma matriz de rotacao 3x3, em forma fechada."""
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
    qv = [0.0, 0.0, 0.0]
    qv[i] = 0.25 * s
    qv[j] = (R[j, i] + R[i, j]) / s
    qv[k] = (R[k, i] + R[i, k]) / s
    return (qv[0], qv[1], qv[2], (R[k, j] - R[j, k]) / s)


# =============================================================================
# Part B - the node
# =============================================================================
class VelocityNode(Node):
    """Moves the end-effector along a circle by velocity control.

    ROS parameters (name, default):
        circle      'C1'        a circle of config/lw3_circles.yaml (load_circle())
        center      [0, 0, 0]   centre (m) of a circle of the group's own; used,
        radius      0.0         with radius (m), when radius > 0
        alpha_dot   pi/2        rad/s
        law         'closed'    'open', 'closed' or 'ik' (E.3: the selected IK solution for T_d(t))
        kp          KP          1/s
        dt          DT          s, the control period
        laps        3
        qdot_max    QDOT_MAX    rad/s
        sigma_min   SIGMA_MIN
        start_time  5.0         s, duration of the motion to the start of the circle

    Subscribes   /joint_states         sensor_msgs/JointState (joints picked by name)
    Publishes    TRAJECTORY_TOPIC      trajectory_msgs/JointTrajectory
                 /lite6_vel/reference  geometry_msgs/PoseStamped, frame BASE_FRAME
                 /lite6_vel/status     std_msgs/String, durability TRANSIENT_LOCAL

    Behaviour, with every time taken from the node's clock:
        1. When the first joint angles are received, it selects, with the
           group's Labwork 2 functions, the solution for the start of the
           circle (t = 0) nearest to the current angles, sends it as a
           trajectory of one point reached in start_time, and publishes the
           status 'moving_to_start'. With no executable solution it publishes
           'unreachable' and does nothing more.
        2. Once start_time has elapsed and every joint is within 1e-2 rad of
           that solution, it publishes 'running'; t = 0 is that instant.
        3. Every dt seconds, with q the latest angles received on
           /joint_states: it publishes T_d(t) on /lite6_vel/reference;
           if the smallest singular value of jacobian(q) is below sigma_min it
           publishes 'singular' and stops; it computes the joint velocities
           dq with the law chosen; if any |dq_i| exceeds qdot_max it publishes
           'too_fast' and stops; otherwise it sends q + dt * dq as a trajectory
           of one point reached in dt.
        4. After laps full turns of the circle it publishes 'done' and stops.
    Stopping means sending nothing more: the controller holds the last target.
    """

    def __init__(self):
        super().__init__('vel_node')

        # --- parametros -------------------------------------------------------
        self.declare_parameter('circle', 'C1')
        self.declare_parameter('center', [0.0, 0.0, 0.0])
        self.declare_parameter('radius', 0.0)
        self.declare_parameter('alpha_dot', math.pi / 2)
        self.declare_parameter('law', 'closed')
        self.declare_parameter('kp', float(KP))
        self.declare_parameter('dt', float(DT))
        self.declare_parameter('laps', 3)
        self.declare_parameter('qdot_max', float(QDOT_MAX))
        self.declare_parameter('sigma_min', float(SIGMA_MIN))
        self.declare_parameter('start_time', 5.0)
        # Opcoes DE DIAGNOSTICO / ROBO REAL (desligadas por defeito = lei (3) exata):
        self.declare_parameter('fb_ramp', 0.0)     # s: o termo Kp*e sobe linearmente de 0 a 1 neste tempo
        self.declare_parameter('fb_vmax', 0.0)     # m/s: satura |Kp*e_pos| (0 = sem saturacao)
        self.declare_parameter('fb_wmax', 0.0)     # rad/s: satura |Kp*e_rot| (0 = sem saturacao)
        self.declare_parameter('predict', False)   # robo real: /joint_states chega a ~10 Hz; entre amostras usa q previsto
        self.declare_parameter('integrate', False)   # robo real: alvo = alvo anterior + dt*dq (nao q medido + dt*dq)
        self.declare_parameter('delay', 0.0)         # s: atraso do controlador; com integrate, compensa os alvos ainda "em voo" no erro
        self.declare_parameter('lead', 0.0)          # com integrate: envia o alvo (1+lead)*dt a frente, em (1+lead)*dt, para o robo nao parar em cada ponto
        self.declare_parameter('lag_max', 0.3)       # rad: com integrate, para se o robo ficar mais atras do alvo que isto
        self.declare_parameter('too_fast_ticks', 1)  # 1 = parar logo (enunciado); n>1: satura dq a qdot_max e so para ao fim de n ticks seguidos

        radius = float(self.get_parameter('radius').value)
        if radius > 0.0:
            self.c = np.asarray(self.get_parameter('center').value, dtype=float)
            self.r = radius
        else:
            self.c, self.r = load_circle(self.get_parameter('circle').value)
        self.alpha_dot = float(self.get_parameter('alpha_dot').value)
        self.law = str(self.get_parameter('law').value)
        if self.law not in ('open', 'closed', 'ik'):
            raise ValueError(f"law must be 'open', 'closed' or 'ik', not {self.law!r}")
        self.kp = float(self.get_parameter('kp').value)
        self.dt = float(self.get_parameter('dt').value)
        self.laps = int(self.get_parameter('laps').value)
        self.qdot_max = float(self.get_parameter('qdot_max').value)
        self.sigma_min = float(self.get_parameter('sigma_min').value)
        self.start_time = float(self.get_parameter('start_time').value)
        self.fb_ramp = float(self.get_parameter('fb_ramp').value)
        self.fb_vmax = float(self.get_parameter('fb_vmax').value)
        self.fb_wmax = float(self.get_parameter('fb_wmax').value)
        self.predict = bool(self.get_parameter('predict').value)
        self.too_fast_ticks = int(self.get_parameter('too_fast_ticks').value)
        self.integrate = bool(self.get_parameter('integrate').value)
        self.lag_max = float(self.get_parameter('lag_max').value)
        self.delay = float(self.get_parameter('delay').value)
        self.lead = float(self.get_parameter('lead').value)
        self.cmd_hist = []          # (instante, alvo enviado) das ultimas ~2 s
        self.q_cmd = None           # com integrate: ultimo alvo enviado (referencia de junta)
        self.n_run_ticks = 0
        self.q_n = 0                # contador de amostras de /joint_states recebidas
        self.q_n_used = -1
        self.q_t = 0.0              # instante da ultima amostra
        self.q_base = None
        self.t_base = 0.0
        self.dq_last = np.zeros(6)  # ultima velocidade comandada
        self.over_count = 0
        self.t_end = self.laps * 2.0 * math.pi / self.alpha_dot     # duracao das voltas

        # --- estado -------------------------------------------------------------
        self.q = None               # ultimos angulos recebidos (6,)
        self.q_start = None         # solucao do ponto inicial
        self.state = 'waiting'      # waiting, moving_to_start, running, ou um estado final
        self.t_move = None          # instante em que comecou o movimento para o inicio
        self.t0 = None              # instante t = 0 da circunferencia
        self.t_resend = None        # ultimo reenvio do alvo inicial

        # --- interfaces -----------------------------------------------------------
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.traj_pub = self.create_publisher(JointTrajectory, TRAJECTORY_TOPIC, 10)
        self.ref_pub = self.create_publisher(PoseStamped, '/lite6_vel/reference', 10)
        self.status_pub = self.create_publisher(String, '/lite6_vel/status', status_qos)
        self.create_subscription(JointState, '/joint_states', self._on_joint_state, 10)
        self.timer = self.create_timer(self.dt, self._tick)

        self.get_logger().info(
            f'circle c={self.c.tolist()} r={self.r} law={self.law} kp={self.kp} dt={self.dt} '
            f'laps={self.laps} qdot_max={self.qdot_max} sigma_min={self.sigma_min}')

    # -------------------------------------------------------------------------
    def _now(self):
        """Tempo do relogio do no (s); respeita use_sim_time."""
        return self.get_clock().now().nanoseconds * 1e-9

    def _set_status(self, status):
        self.state = status
        msg = String()
        msg.data = status
        self.status_pub.publish(msg)
        self.get_logger().info(f'status: {status}')
        if self.integrate and status in ('too_fast', 'singular') and self.q is not None:
            # robo real: o alvo enviado esta a frente do robo; sem isto ele "dava um esticao" ate la.
            # Manda-o parar onde esta (alvo = posicao medida, em 1 s).
            self._send_target(self.q, 1.0)

    def _send_target(self, q_target, duration):
        """Envia ao controlador uma trajetoria de um ponto, a atingir em `duration` segundos."""
        point = JointTrajectoryPoint()
        point.positions = [float(x) for x in q_target]
        sec = int(duration)
        point.time_from_start = Duration(sec=sec, nanosec=int(round((duration - sec) * 1e9)))
        msg = JointTrajectory()
        msg.joint_names = list(JOINT_NAMES)
        msg.points = [point]
        self.traj_pub.publish(msg)

    def _on_joint_state(self, msg):
        try:
            self.q = np.array([msg.position[msg.name.index(n)] for n in JOINT_NAMES], dtype=float)
            self.q_n += 1
            self.q_t = self._now()
        except ValueError:          # mensagem sem as seis juntas
            return

    # -------------------------------------------------------------------------
    def _tick(self):
        if self.q is None:
            return
        q = self.q.copy()

        # 1. primeira leitura: escolher a solucao do ponto inicial e ir para la
        if self.state == 'waiting':
            T0, _ = circle_reference(0.0, self.c, self.r, self.alpha_dot)
            self.q_start = select_solution(inverse_kinematics(T0), q)
            if self.q_start is None:
                self._set_status('unreachable')
                return
            self._send_target(self.q_start, self.start_time)
            self.t_move = self._now()
            self.t_resend = self.t_move + self.start_time
            self._set_status('moving_to_start')
            return

        # 2. esperar pelo fim do movimento e pela convergencia (1e-2 rad em todas as juntas)
        if self.state == 'moving_to_start':
            now = self._now()
            if now - self.t_move >= self.start_time:
                if np.max(np.abs(q - self.q_start)) < 1e-2:
                    self.t0 = now
                    self._set_status('running')
                elif now - self.t_resend >= 2.0:
                    # uma junta assentou fora dos 1e-2 rad: reenviar o alvo em vez de esperar para sempre
                    self.get_logger().warn(
                        f'start not reached (max error {np.max(np.abs(q - self.q_start)):.4f} rad): resending')
                    self._send_target(self.q_start, 2.0)
                    self.t_resend = now
            return

        if self.state != 'running':
            return                  # estado final: nada mais e enviado

        # 3. um periodo de controlo
        t = self._now() - self.t0
        if t >= self.t_end:         # 4. voltas completas
            self._set_status('done')
            return
        T_d, V_d = circle_reference(t, self.c, self.r, self.alpha_dot)

        ref = PoseStamped()
        ref.header.stamp = self.get_clock().now().to_msg()
        ref.header.frame_id = BASE_FRAME
        ref.pose.position.x, ref.pose.position.y, ref.pose.position.z = (float(x) for x in T_d[:3, 3])
        qx, qy, qz, qw = _quaternion_from_matrix(T_d[:3, :3])
        ref.pose.orientation.x, ref.pose.orientation.y = qx, qy
        ref.pose.orientation.z, ref.pose.orientation.w = qz, qw
        self.ref_pub.publish(ref)

        if self.predict:
            # amostra nova: reinicia a base; senao avanca a base com a velocidade comandada (dead-reckoning)
            if self.q_n != self.q_n_used:
                self.q_n_used = self.q_n
                self.q_base = q.copy()
                self.t_base = self.q_t
            age = min(max(self._now() - self.t_base, 0.0), 0.3)
            q = self.q_base + self.dq_last * age

        if self.integrate:
            if self.q_cmd is None:
                self.q_cmd = self.q_start.copy()
            q_j = self.q_cmd                    # onde se avalia J e de onde parte o proximo alvo
            q_e = q                             # estimativa da posicao real para o erro de realimentacao
            if self.delay > 0.0 and self.cmd_hist:
                t_old = self._now() - self.delay
                q_old = self.q_start
                for (tc, qc) in self.cmd_hist:
                    if tc <= t_old:
                        q_old = qc
                    else:
                        break
                q_e = q + (self.q_cmd - q_old)  # medido + o que ja foi comandado e o robo ainda nao executou
            lag = float(np.max(np.abs(self.q_cmd - q)))
            if lag > self.lag_max:
                self.get_logger().warn(f'robo {lag:.3f} rad atras do alvo (> lag_max={self.lag_max}): a parar')
                self._set_status('too_fast')
                return
        else:
            q_j = q
            q_e = q

        sigma = float(np.linalg.svd(jacobian(q), compute_uv=False)[-1])
        if sigma < self.sigma_min:
            self.get_logger().warn(f'sigma(J)={sigma:.4f} < sigma_min={self.sigma_min}')
            self._set_status('singular')
            return

        if self.law == 'open':
            dq = open_loop_step(q_j, V_d)
        elif self.law == 'closed':
            e = pose_error(forward_kinematics(q_e), T_d)
            if self.n_run_ticks < 3:        # diagnostico: erro nos primeiros ticks em running
                self.get_logger().info(
                    f'[diag] t={t:.3f} |e_pos|={1e3 * np.linalg.norm(e[:3]):.2f} mm '
                    f'|e_rot|={math.degrees(np.linalg.norm(e[3:])):.3f} deg '
                    f'max|q-q_start|={np.max(np.abs(q - self.q_start)):.4f} rad')
            if self.integrate or self.fb_ramp > 0.0 or self.fb_vmax > 0.0 or self.fb_wmax > 0.0:
                fb = self.kp * e
                if self.fb_ramp > 0.0:
                    fb = fb * min(1.0, t / self.fb_ramp)
                for sl, lim in ((slice(0, 3), self.fb_vmax), (slice(3, 6), self.fb_wmax)):
                    n = float(np.linalg.norm(fb[sl]))
                    if lim > 0.0 and n > lim:
                        fb[sl] = fb[sl] * (lim / n)
                dq = _inverse_velocity(q_j, np.asarray(V_d, dtype=float) + fb)
            else:
                dq = closed_loop_step(q, T_d, V_d, self.kp)
        else:                       # 'ik': E.3, send the selected IK solution for T_d(t)
            q_next = select_solution(inverse_kinematics(T_d), q_j)
            if q_next is None:
                self.get_logger().warn('no executable IK solution for T_d(t)')
                self._set_status('unreachable')
                return
            dq = (q_next - q_j) / self.dt

        self.n_run_ticks += 1
        if np.max(np.abs(dq)) <= self.qdot_max:
            self.over_count = 0
        elif self.too_fast_ticks > 1 and self.over_count + 1 < self.too_fast_ticks:
            # excesso curto: satura (mantem a direcao) em vez de abortar; o limite de seguranca nunca e excedido
            self.over_count += 1
            dq = dq * (self.qdot_max / float(np.max(np.abs(dq))))
        else:
            self.get_logger().warn(f'max|dq|={np.max(np.abs(dq)):.3f} > qdot_max={self.qdot_max}')
            if self.law == 'closed':        # diagnostico: de onde vem a velocidade
                e = pose_error(forward_kinematics(q), T_d)
                self.get_logger().warn(
                    f'[diag too_fast] t={t:.3f} dq={np.round(dq, 3).tolist()} '
                    f'dq_aberta={np.round(open_loop_step(q, V_d), 3).tolist()} '
                    f'e_pos(mm)={np.round(1e3 * e[:3], 2).tolist()} e_rot(deg)={np.round(np.degrees(e[3:]), 3).tolist()} '
                    f'q-q_start={np.round(q - self.q_start, 4).tolist()}')
            self._set_status('too_fast')
            return

        self.dq_last = dq.copy()
        target = q_j + self.dt * dq
        send_to, send_dur = target, self.dt
        if self.integrate and self.lead > 0.0:
            send_to, send_dur = q_j + (1.0 + self.lead) * self.dt * dq, (1.0 + self.lead) * self.dt
        if self.integrate:
            self.q_cmd = target.copy()
            now = self._now()
            self.cmd_hist.append((now, target.copy()))
            while len(self.cmd_hist) > 1 and self.cmd_hist[0][0] < now - 2.0:
                self.cmd_hist.pop(0)
        self._send_target(send_to, send_dur)


def main(args=None):
    """PROVIDED. Entry point of ``ros2 run lite6_velocity vel_node``."""
    if rclpy is None:
        raise RuntimeError('ROS 2 (rclpy) is not available')
    rclpy.init(args=args)
    node = VelocityNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
