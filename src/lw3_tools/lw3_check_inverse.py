"""LW3 R3.3 - verificacao numerica da inversa analitica por blocos (ferramenta do grupo, fora do pacote).

Para N poses q aleatorias dentro de JOINT_LIMITS e velocidades V aleatorias, mede
    max |J(q) @ _inverse_velocity(q, V) - V|
e compara com np.linalg.solve(J, V) (so como referencia numerica; o no usa a forma fechada).
Uso: python3 lw3_check_inverse.py [N] [semente]
"""
import sys
import numpy as np
from lite6_ik.inverse_kinematics import JOINT_LIMITS
from lite6_velocity.velocity_control import jacobian, _inverse_velocity

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
lo, hi = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
err, sig, dev = [], [], []
for _ in range(n):
    q = rng.uniform(lo, hi)
    V = rng.normal(size=6)
    J = jacobian(q)
    dq = _inverse_velocity(q, V)
    ref = np.linalg.solve(J, V)
    err.append(np.max(np.abs(J @ dq - V)))
    sig.append(np.linalg.svd(J, compute_uv=False)[-1])
    dev.append(np.max(np.abs(dq - ref)) / max(1.0, np.max(np.abs(ref))))
err, sig, dev = map(np.array, (err, sig, dev))
print(f'{n} poses aleatorias dentro de JOINT_LIMITS; sigma(J) entre {sig.min():.2e} e {sig.max():.3f} (mediana {np.median(sig):.3f})')
for thr in (0.05, 0.02, 0.005):
    m = sig > thr
    print(f'sigma > {thr:<5}: {int(m.sum()):6d} poses   max|J dq - V| = {err[m].max():.2e}   desvio relativo max vs solve = {dev[m].max():.2e}')
print(f'todas          : max|J dq - V| = {err.max():.2e}  (pior caso com sigma = {sig[err.argmax()]:.2e})')
