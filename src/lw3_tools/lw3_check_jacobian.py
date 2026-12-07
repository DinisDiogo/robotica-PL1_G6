"""LW3 - verificacao do Jacobiano (ferramenta do grupo, fora do pacote).

Compara jacobian(q) (geometrico, a partir da FK do LW1) com um Jacobiano numerico
obtido por diferencas finitas centradas da forward_kinematics:
  coluna linear  = (p(q+h e_i) - p(q-h e_i)) / 2h
  coluna angular = (phi(R(q+h e_i) R(q)^T) - phi(R(q-h e_i) R(q)^T)) / 2h
em 1000 configuracoes aleatorias. Uso: python3 lw3_check_jacobian.py
"""
import numpy as np
from lite6_kinematics.forward_kinematics import forward_kinematics
from lite6_velocity.velocity_control import jacobian, rotation_vector

rng = np.random.default_rng(0)
h = 1e-7
worst = 0.0
for _ in range(1000):
    q = rng.uniform(-np.pi, np.pi, 6)
    J = jacobian(q)
    Jn = np.zeros((6, 6))
    R0 = forward_kinematics(q)[:3, :3]
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = h
        Tp, Tm = forward_kinematics(q + dq), forward_kinematics(q - dq)
        Jn[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)
        Jn[3:, i] = (rotation_vector(Tp[:3, :3] @ R0.T) - rotation_vector(Tm[:3, :3] @ R0.T)) / (2 * h)
    worst = max(worst, float(np.abs(J - Jn).max()))
print(f"max |J - J_num| em 1000 configuracoes aleatorias: {worst:.3e}")
