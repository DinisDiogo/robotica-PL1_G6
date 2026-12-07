"""LW3 Parte C/D - registo e metricas de uma execucao (ferramenta do grupo, fora do pacote).

Arrancar ANTES do vel_node. Durante o estado 'running' regista a pose medida de link_eef e os
angulos/velocidades de junta de /joint_states. Quando o vel_node publica um estado final
(done, singular, too_fast, unreachable) grava o CSV bruto, calcula as metricas da Tabela 3
(er, ez, etheta, es, qdot_i), acrescenta uma linha a results/summary.csv, imprime o resumo e
guarda os graficos.

Fonte da pose medida (parametro source):
  tf          Gazebo: transformacao tf link_base -> link_eef
  controller  Robo: pose reportada pelo controlador em /ufactory/robot_states (mm e rad, RPY fixos
              XYZ: R = Rz(yaw) Ry(pitch) Rx(roll)), com o offset do TCP removido: T_eef = T_ctrl T_off^-1.
              O tf (da cinematica direta dos angulos) e tambem registado, para comparar.

  python3 lw3_record.py --ros-args -p use_sim_time:=true -p circle:=C1 -p laps:=3 -p tag:=C1_closed
  python3 lw3_record.py --ros-args -p source:=controller -p circle:=C1 -p laps:=3 -p tag:=R_C1_closed
  (circunferencia propria: -p center:="[0.25,-0.10,0.20]" -p radius:=0.04)
"""
import csv
import math
import os
import sys
import time

import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
FINAL = ('done', 'singular', 'too_fast', 'unreachable')
ALPHA_DOT = math.pi / 2
NCOL = 25      # t, p(3), R(9), q(6), qdot(6); as colunas seguintes (tf) sao extra


def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_to_matrix(x_mm, y_mm, z_mm, roll, pitch, yaw):
    """Pose do controlador (mm, rad; RPY fixos XYZ) -> matriz 4x4 em metros."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = np.array([x_mm, y_mm, z_mm]) * 1e-3
    return T


def analyse(rows, c, r, alpha_dot, laps, tag, out_dir=OUT_DIR, final_status=''):
    """rows: (N, >=25) t, p(3), R(9, por linhas), q(6), qdot(6). Devolve dicionario de metricas."""
    from lite6_velocity.velocity_control import circle_reference, rotation_vector
    a = np.asarray(rows, dtype=float)
    t, p, R, q, qd = a[:, 0], a[:, 1:4], a[:, 4:13].reshape(-1, 3, 3), a[:, 13:19], a[:, 19:25].copy()
    qd_source = 'joint_states'
    if not np.all(np.isfinite(qd)) or np.all(np.abs(qd) < 1e-12):   # sem velocidade medida: derivar dos angulos
        qd = np.gradient(q, t, axis=0)
        qd_source = 'diferencas finitas dos angulos'
    c = np.asarray(c, dtype=float)
    er = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) - r
    ez = p[:, 2] - c[2]
    Rd = circle_reference(0.0, c, r, alpha_dot)[0][:3, :3]
    eth = np.array([np.linalg.norm(rotation_vector(Rd.T @ Ri)) for Ri in R])
    pd = np.array([circle_reference(ti, c, r, alpha_dot)[0][:3, 3] for ti in t])
    es = np.linalg.norm(p - pd, axis=1)
    m = {'tag': tag, 'final_status': final_status, 'n': len(t),
         'max_er_mm': float(np.max(np.abs(er)) * 1e3), 'max_ez_mm': float(np.max(np.abs(ez)) * 1e3),
         'max_etheta_deg': float(np.degrees(np.max(eth))), 'max_es_mm': float(np.max(es) * 1e3),
         'max_qdot_rad_s': np.max(np.abs(qd), axis=0).tolist(), 'qdot_source': qd_source}
    if a.shape[1] >= NCOL + 3:                           # pose tf registada tambem (robo)
        m['max_ctrl_vs_tf_mm'] = float(np.max(np.linalg.norm(p - a[:, NCOL:NCOL + 3], axis=1)) * 1e3)
    try:                                                  # sigma(J) ao longo do tempo (C.3)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from lw3_sigma import sigma_series
        sg = sigma_series(q)
        m['sigma_start'], m['sigma_min'], m['sigma_end'] = float(sg[0]), float(np.min(sg)), float(sg[-1])
        m['sigma_t'] = float(t[int(np.argmin(sg))])
    except Exception as exc:                              # noqa: BLE001
        sg = None
        print(f'sigma(J) nao calculado: {exc}')
    period = 2 * math.pi / alpha_dot
    m['per_lap'] = []
    for k in range(1, int(laps) + 1):                     # er e ez no fim de cada volta (E.1)
        i = int(np.argmin(np.abs(t - k * period)))
        if abs(t[i] - k * period) < 0.5:
            m['per_lap'].append((k, float(er[i] * 1e3), float(ez[i] * 1e3)))
    os.makedirs(out_dir, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5))
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(c[0] + r * np.cos(th), c[1] + r * np.sin(th), 'k--', label='desejada')
        ax.plot(p[:, 0], p[:, 1], 'r', label='medida')
        ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.legend(); ax.grid(True)
        fig.savefig(os.path.join(out_dir, f'{tag}_topview.png'), dpi=150, bbox_inches='tight'); plt.close(fig)
        fig, axs = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
        for ax_, y, lab in zip(axs, (er * 1e3, ez * 1e3, np.degrees(eth), es * 1e3),
                               ('er (mm)', 'ez (mm)', 'etheta (graus)', 'es (mm)')):
            ax_.plot(t, y); ax_.set_ylabel(lab); ax_.grid(True)
        axs[-1].set_xlabel('t (s)')
        fig.savefig(os.path.join(out_dir, f'{tag}_errors.png'), dpi=150, bbox_inches='tight'); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 4))
        for i in range(6):
            ax.plot(t, qd[:, i], label=f'qdot{i + 1}')
        ax.set_xlabel('t (s)'); ax.set_ylabel('rad/s'); ax.legend(ncol=3); ax.grid(True)
        fig.savefig(os.path.join(out_dir, f'{tag}_qdot.png'), dpi=150, bbox_inches='tight'); plt.close(fig)
    except ImportError:
        print('matplotlib nao disponivel: graficos nao gerados (os CSV ficam gravados).')
    if sg is not None:
        with open(os.path.join(out_dir, f'{tag}_sigma.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'sigma'])
            w.writerows(zip(t, sg))
        try:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(t, sg, label='sigma(J)')
            ax.set_xlabel('t (s)'); ax.set_ylabel('sigma(J)'); ax.grid(True); ax.legend()
            fig.savefig(os.path.join(out_dir, f'{tag}_sigma.png'), dpi=150, bbox_inches='tight'); plt.close(fig)
        except NameError:
            pass
    summary = os.path.join(out_dir, 'summary.csv')
    new = not os.path.exists(summary)
    with open(summary, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['tag', 'final_status', 'n', 'max_er_mm', 'max_ez_mm', 'max_etheta_deg', 'max_es_mm',
                        'max_qdot_all_rad_s'] + [f'max_qdot{i}' for i in range(1, 7)])
        w.writerow([tag, final_status, m['n'], f"{m['max_er_mm']:.4f}", f"{m['max_ez_mm']:.4f}",
                    f"{m['max_etheta_deg']:.5f}", f"{m['max_es_mm']:.4f}",
                    f"{max(m['max_qdot_rad_s']):.4f}"] + [f'{x:.4f}' for x in m['max_qdot_rad_s']])
    return m


def print_summary(m):
    print(f"\n=== {m['tag']}  estado final: {m['final_status']}  amostras: {m['n']} ===")
    print(f"max |er| = {m['max_er_mm']:.3f} mm   max |ez| = {m['max_ez_mm']:.3f} mm   "
          f"max etheta = {m['max_etheta_deg']:.4f} graus   max es = {m['max_es_mm']:.3f} mm")
    print('max |qdot_i| (rad/s): ' + ', '.join(f'{x:.3f}' for x in m['max_qdot_rad_s'])
          + f"   [{m['qdot_source']}]")
    if 'max_ctrl_vs_tf_mm' in m:
        print(f"controlador vs tf (cinematica direta): max {m['max_ctrl_vs_tf_mm']:.3f} mm")
    if 'sigma_min' in m:
        print(f"sigma(J): inicio {m['sigma_start']:.4f}   minimo {m['sigma_min']:.4f} (t={m['sigma_t']:.2f} s)   fim {m['sigma_end']:.4f}")
    for k, e1, e2 in m['per_lap']:
        print(f'  fim da volta {k}: er = {e1:+.3f} mm   ez = {e2:+.3f} mm')


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener
    from lite6_velocity.velocity_control import JOINT_NAMES, load_circle
    try:
        from xarm_msgs.msg import RobotMsg
    except ImportError:
        RobotMsg = None

    class Recorder(Node):
        def __init__(self):
            super().__init__('lw3_record')
            self.declare_parameter('circle', 'C1')
            self.declare_parameter('center', [0.0, 0.0, 0.0])
            self.declare_parameter('radius', 0.0)
            self.declare_parameter('alpha_dot', ALPHA_DOT)
            self.declare_parameter('laps', 3)
            self.declare_parameter('tag', 'run')
            self.declare_parameter('rate', 50.0)
            self.declare_parameter('out_dir', OUT_DIR)
            self.declare_parameter('source', 'tf')
            radius = float(self.get_parameter('radius').value)
            if radius > 0.0:
                self.c, self.r = np.asarray(self.get_parameter('center').value, float), radius
            else:
                self.c, self.r = load_circle(self.get_parameter('circle').value)
            self.alpha_dot = float(self.get_parameter('alpha_dot').value)
            self.laps = int(self.get_parameter('laps').value)
            self.tag = str(self.get_parameter('tag').value)
            self.out_dir = str(self.get_parameter('out_dir').value)
            self.source = str(self.get_parameter('source').value)
            if self.source not in ('tf', 'controller'):
                raise ValueError("source deve ser 'tf' ou 'controller'")
            if self.source == 'controller' and RobotMsg is None:
                raise RuntimeError('xarm_msgs nao disponivel: source:=controller exige o contentor com o xarm_ros2')
            self.q = self.qd = None
            self.T_ctrl = None
            self.rows = []
            self.t_run = None
            self.status = ''
            self.finished = False
            self.seen_start = False
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.t_start = time.monotonic()   # tempo real (o relogio simulado pode ainda nao ter chegado)
            self.create_subscription(JointState, '/joint_states', self.on_js, 10)
            if self.source == 'controller':
                self.create_subscription(RobotMsg, '/ufactory/robot_states', self.on_robot, 10)
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(String, '/lite6_vel/status', self.on_status, qos)
            self.create_timer(1.0 / float(self.get_parameter('rate').value), self.sample)
            self.get_logger().info(f'a registar {self.tag} (fonte: {self.source}); arranque agora o vel_node')

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_js(self, msg):
            try:
                idx = [msg.name.index(n) for n in JOINT_NAMES]
            except ValueError:
                return
            self.q = np.array([msg.position[i] for i in idx])
            self.qd = (np.array([msg.velocity[i] for i in idx])
                       if len(msg.velocity) == len(msg.name) else np.full(6, np.nan))

        def on_robot(self, msg):
            p, off = list(msg.pose), list(msg.offset)
            if len(p) < 6:
                return
            T = pose_to_matrix(*p[:6])
            if len(off) >= 6 and any(abs(x) > 1e-9 for x in off[:6]):
                T = T @ np.linalg.inv(pose_to_matrix(*off[:6]))      # remover o offset do TCP
            self.T_ctrl = T

        def on_status(self, msg):
            # O estado e TRANSIENT_LOCAL: ao arrancar recebe-se o ultimo estado de uma execucao anterior
            # (ou de um vel_node esquecido a correr). Por isso so se aceita o que vem depois de
            # 'moving_to_start' desta execucao. 'unreachable' (que nao passa por moving_to_start)
            # so e aceite apos 4 s.
            if msg.data == 'moving_to_start':
                self.seen_start = True
            elif not self.seen_start and not (msg.data == 'unreachable'
                                              and time.monotonic() - self.t_start > 4.0):
                self.get_logger().info(f'(estado antigo ignorado: {msg.data})')
                return
            self.status = msg.data
            self.get_logger().info(f'status: {self.status}')
            if self.status == 'running' and self.t_run is None:
                self.t_run = self.now()
            if self.status in FINAL and not self.finished:
                self.finished = True
                self.finish()

        def sample(self):
            if self.status != 'running' or self.t_run is None or self.q is None or self.finished:
                return
            try:
                tr = self.tf_buffer.lookup_transform('link_base', 'link_eef', rclpy.time.Time())
                tl, ro = tr.transform.translation, tr.transform.rotation
                R_tf, p_tf = quat_to_matrix(ro.x, ro.y, ro.z, ro.w), [tl.x, tl.y, tl.z]
            except Exception:
                R_tf = p_tf = None
            if self.source == 'tf':
                if R_tf is None:
                    return
                p, R, extra = p_tf, R_tf, []
            else:
                if self.T_ctrl is None:
                    return
                p, R = self.T_ctrl[:3, 3], self.T_ctrl[:3, :3]
                extra = list(p_tf) if p_tf is not None else [float('nan')] * 3
            self.rows.append([self.now() - self.t_run, *p, *R.flatten(), *self.q, *self.qd, *extra])

        def finish(self):
            os.makedirs(self.out_dir, exist_ok=True)
            path = os.path.join(self.out_dir, f'{self.tag}_raw.csv')
            with open(path, 'w', newline='') as f:
                w = csv.writer(f)
                head = (['t', 'x', 'y', 'z'] + [f'R{i}{j}' for i in range(1, 4) for j in range(1, 4)]
                        + [f'q{i}' for i in range(1, 7)] + [f'qdot{i}' for i in range(1, 7)])
                if self.source == 'controller':
                    head += ['tf_x', 'tf_y', 'tf_z']
                w.writerow(head)
                w.writerows(self.rows)
            self.get_logger().info(f'CSV bruto: {path} ({len(self.rows)} amostras)')
            if len(self.rows) > 3:
                print_summary(analyse(self.rows, self.c, self.r, self.alpha_dot, self.laps,
                                      self.tag, self.out_dir, self.status))
            else:
                print(f'=== {self.tag}: estado final {self.status}, apenas {len(self.rows)} amostras em running ===')
                with open(os.path.join(self.out_dir, 'summary.csv'), 'a', newline='') as f:
                    csv.writer(f).writerow([self.tag, self.status, len(self.rows)])
            raise SystemExit

    rclpy.init(args=sys.argv)
    node = Recorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
