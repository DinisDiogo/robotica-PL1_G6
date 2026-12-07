"""LW3 Parte A.2 - exequibilidade das circunferencias (ferramenta do grupo, fora do pacote).

Para cada circunferencia: amostra N pontos de uma volta, resolve a IK do LW2 em cada um,
segue o ramo escolhido no ponto inicial (solucao mais proxima de q_start) e verifica:
  - se todos os pontos tem solucao dentro de JOINT_LIMITS;
  - se ha mudanca de configuracao (select_solution salta para outro ramo / salto de juntas);
  - o menor valor singular sigma(J) ao longo da volta.
Uso: python3 lw3_partA2.py [N] [--circle cx cy cz r]
"""
import sys, math, csv
import numpy as np
from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution, JOINT_LIMITS
from lite6_velocity.velocity_control import circle_reference, jacobian, load_circle

ALPHA_DOT = math.pi / 2
Q_START = np.zeros(6)          # configuracao antes de ir para o inicio (home = zeros)


def analyse(name, c, r, n=720, writer=None):
    period = 2 * math.pi / ALPHA_DOT
    q_prev = None
    sig_min, sig_t, max_step, n_fail, n_switch = np.inf, None, 0.0, 0, 0
    for k in range(n + 1):
        t = period * k / n
        T_d, _ = circle_reference(t, c, r, ALPHA_DOT)
        sols = inverse_kinematics(T_d)
        q = select_solution(sols, Q_START if q_prev is None else q_prev)
        if q is None:
            n_fail += 1
            if writer: writer.writerow([name, t, 'unreachable'] + [''] * 7)
            continue
        if q_prev is not None:
            step = float(np.max(np.abs(q - q_prev)))
            max_step = max(max_step, step)
            if step > 0.2:           # salto >> passo normal: outro ramo (mudanca de configuracao)
                n_switch += 1
        s = float(np.linalg.svd(jacobian(q), compute_uv=False)[-1])
        if s < sig_min:
            sig_min, sig_t = s, t
        if writer: writer.writerow([name, t, 'ok'] + list(q) + [s])
        q_prev = q
    print(f"{name}: c={c.tolist()} r={r}  pontos sem solucao={n_fail}/{n+1}  "
          f"mudancas de configuracao={n_switch}  max|dq| entre amostras={max_step:.4f} rad  "
          f"sigma_min={sig_min:.4f} (t={sig_t:.2f} s)")


if __name__ == '__main__':
    args = sys.argv[1:]
    n = int(args[0]) if args and args[0].isdigit() else 720
    with open('lw3_partA2.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['circle', 't', 'status', 'q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'sigma_min'])
        for name in ('C1', 'C2', 'C3'):
            c, r = load_circle(name)
            analyse(name, c, r, n, w)
        if '--circle' in args:
            i = args.index('--circle')
            cx, cy, cz, rr = map(float, args[i + 1:i + 5])
            analyse('propria', np.array([cx, cy, cz]), rr, n, w)
