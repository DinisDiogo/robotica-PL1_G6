#!/usr/bin/env python3
"""LW3 - teste de resposta do controlador de trajetoria (ferramenta do grupo, fora do pacote).

Mexe SO na junta 6 (rotacao do punho, +-0.3 rad no maximo, cerca de 17 graus) para medir como o
lite6_traj_controller executa alvos de um ponto. Nao usa o vel_node.

Uso (robo real, com a mao na paragem de emergencia):
    python3 lw3_step_test.py            # corre os 4 testes por ordem e imprime o resumo

Testes:
  A) degrau de 0.10 rad com duracao 0.05 s   -> atraso, tempo ate chegar
  B) degrau de 0.10 rad com duracao 1.00 s   -> o controlador respeita a duracao?
  C) fluxo "medido":  alvo = q_medido + v*dt  (como o vel_node), v = 0.10 rad/s, 3 s
  D) fluxo "integrado": alvo = alvo_anterior + v*dt, v = 0.10 rad/s, 3 s
Em C e D imprime a velocidade REAL da junta 6 (de /joint_states) contra os 0.10 rad/s pedidos.
No fim volta a junta 6 ao valor inicial.
"""
import sys
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
TOPIC = '/lite6_traj_controller/joint_trajectory'
DT = 0.05
V = 0.10


class T(Node):
    def __init__(self):
        super().__init__('lw3_step_test')
        self.pub = self.create_publisher(JointTrajectory, TOPIC, 10)
        self.create_subscription(JointState, '/joint_states', self.cb, 10)
        self.q = None
        self.log = []                      # (t, q6)

    def cb(self, m):
        try:
            self.q = np.array([m.position[m.name.index(n)] for n in NAMES])
        except ValueError:
            return
        self.log.append((time.monotonic(), self.q[5]))

    def send(self, q, dur):
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in q]
        s = int(dur)
        p.time_from_start = Duration(sec=s, nanosec=int(round((dur - s) * 1e9)))
        m = JointTrajectory()
        m.joint_names = NAMES
        m.points = [p]
        self.pub.publish(m)

    def spin_for(self, secs):
        t_end = time.monotonic() + secs
        while time.monotonic() < t_end:
            rclpy.spin_once(self, timeout_sec=0.005)


def step(n, dq, dur, label, watch=3.0):
    q0 = n.q.copy()
    n.log.clear()
    n.spin_for(0.3)
    t0 = time.monotonic()
    tgt = q0.copy()
    tgt[5] += dq
    n.send(tgt, dur)
    n.spin_for(watch)
    a = np.array([(t - t0, q - q0[5]) for t, q in n.log if t >= t0])
    if len(a) == 0:
        print(f'{label}: sem amostras'); return
    moved = np.where(np.abs(a[:, 1]) > 0.005)[0]
    lat = a[moved[0], 0] if len(moved) else float('nan')
    reach = np.where(np.abs(a[:, 1]) >= 0.9 * abs(dq))[0]
    t90 = a[reach[0], 0] if len(reach) else float('nan')
    rate = (len(a) - 1) / (a[-1, 0] - a[0, 0]) if len(a) > 1 else float('nan')
    print(f'{label}: pedido {dq:+.3f} rad em {dur:.2f} s | 1o movimento ao fim de {lat:.2f} s | '
          f'90% ao fim de {t90:.2f} s | valor final {a[-1, 1]:+.3f} rad | joint_states a {rate:.1f} Hz')


def stream(n, integrated, label, secs=3.0):
    q0 = n.q.copy()
    n.log.clear()
    tgt = q0.copy()
    t0 = time.monotonic()
    nxt = t0
    while time.monotonic() - t0 < secs:
        n.spin_for(0.002)
        if time.monotonic() >= nxt:
            nxt += DT
            if integrated:
                tgt[5] += V * DT
                n.send(tgt, DT)
            else:
                tt = n.q.copy()
                tt[5] += V * DT
                n.send(tt, DT)
    n.spin_for(0.5)
    a = np.array([(t - t0, q - q0[5]) for t, q in n.log if t >= t0])
    ok = (a[:, 0] > 1.0) & (a[:, 0] < secs)
    if ok.sum() > 3:
        slope = np.polyfit(a[ok, 0], a[ok, 1], 1)[0]
    else:
        slope = float('nan')
    print(f'{label}: pedido {V:.3f} rad/s | velocidade real da junta 6 (t=1..{secs:.0f} s) = {slope:+.3f} rad/s | '
          f'deslocamento total {a[-1, 1]:+.3f} rad (pedido {V * secs:.3f})')


def main():
    rclpy.init()
    n = T()
    while n.q is None:
        rclpy.spin_once(n, timeout_sec=0.1)
    n.spin_for(0.5)
    home = n.q.copy()
    print('junta 6 inicial =', round(float(home[5]), 4), 'rad')
    try:
        step(n, 0.10, 0.05, 'A degrau/0.05 s')
        n.send(home, 2.0); n.spin_for(3.0)
        step(n, 0.10, 1.00, 'B degrau/1.00 s')
        n.send(home, 2.0); n.spin_for(3.0)
        stream(n, False, 'C fluxo medido   ')
        n.send(home, 2.0); n.spin_for(3.0)
        stream(n, True, 'D fluxo integrado')
    finally:
        n.send(home, 2.0); n.spin_for(3.0)
        print('junta 6 final   =', round(float(n.q[5]), 4), 'rad (inicial', round(float(home[5]), 4), ')')
        n.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    main()
