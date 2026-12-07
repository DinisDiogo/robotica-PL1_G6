"""LW3 Parte C.3/D - sigma(J) ao longo do tempo a partir de CSV brutos (ferramenta do grupo, fora do pacote).

Uso: python3 lw3_sigma.py results/sim_C3_closed_3_raw.csv [outros.csv ...]
Para cada CSV: imprime sigma(J) no inicio, o minimo (e quando) e no fim; grava <csv sem _raw>_sigma.csv
e, se houver matplotlib, <csv sem _raw>_sigma.png. O lw3_record.py usa sigma_series() no analyse().
"""
import csv
import os
import sys
import numpy as np


def sigma_series(q):
    """sigma(J) = menor valor singular de jacobian(q) para cada linha de q (N, 6)."""
    from lite6_velocity.velocity_control import jacobian
    return np.array([np.linalg.svd(jacobian(qi), compute_uv=False)[-1] for qi in q])


def report(path, sigma_min=0.05):
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r['t']) for r in rows])
    q = np.array([[float(r[f'q{i}']) for i in range(1, 7)] for r in rows])
    s = sigma_series(q)
    k = int(np.argmin(s))
    base = path[:-8] if path.endswith('_raw.csv') else os.path.splitext(path)[0]
    with open(base + '_sigma.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'sigma'])
        w.writerows(zip(t, s))
    print(f'{os.path.basename(path)}: n={len(t)}  sigma inicio={s[0]:.4f}  minimo={s[k]:.4f} (t={t[k]:.2f} s)  fim={s[-1]:.4f}  sigma_min do no={sigma_min}')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(t, s, label='sigma(J)')
        ax.axhline(sigma_min, color='r', ls='--', label='sigma_min')
        ax.set_xlabel('t (s)'); ax.set_ylabel('sigma(J)'); ax.grid(True); ax.legend()
        fig.savefig(base + '_sigma.png', dpi=150, bbox_inches='tight'); plt.close(fig)
    except ImportError:
        print('  matplotlib nao disponivel: grafico nao gerado')
    return t, s


if __name__ == '__main__':
    for p in sys.argv[1:]:
        report(p)
