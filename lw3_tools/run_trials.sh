#!/usr/bin/env bash
# LW3 - corre ensaios em sequencia (recorder + vel_node), um de cada vez.
# Uso, dentro do contentor, em ~/dev_ws/src/lw3_tools:
#     bash run_trials.sh <conjunto>
# Conjuntos de ensaios no Gazebo (precisam do "lab sim-lite" a correr, em Play):
#     sim_partC   C1, circunferencia propria e C3 (parte C)            ~ 2 min
#     sim_E1      5 voltas de C1, malha aberta e fechada               ~ 1 min
#     sim_E2      malha fechada em C1, Kp x dt (12 combinacoes)        ~ 6 min
#     sim_E3      C1 com a lei por IK (e C3 por IK, que bate no limite) ~ 1 min
#     sim_C3singular  C3 com qdot_max alto: paragem por 'singular'     ~ 30 s
#     sim_all     todos os anteriores
# Conjunto para o robo real (precisa do "lab real 192.168.1.160" a correr):
#     real        R1 C1, R2 propria, R3 C3, R4 C1 aberta 5 voltas, R5 C1 fechada 5 voltas
# Os resultados ficam em results/ (CSV bruto, graficos e summary.csv).
set -u
trap 'pkill -KILL -f lite6_velocity/vel_node 2>/dev/null; pkill -KILL -f lw3_record.py 2>/dev/null' EXIT
cd "$(dirname "$0")"

SET=${1:-}
case "$SET" in
  real|real_diag|real_R1|real_R2|real_R3|real_R4|real_R5) MODE=real ;;
  sim_partC|sim_E1|sim_E2|sim_E3|sim_C3singular|sim_all) MODE=sim ;;
  *) sed -n '2,17p' "$0"; exit 1 ;;
esac

if [ "$MODE" = real ]; then
  SIM=(); SOURCE=controller; START_EXTRA=(-p start_time:=8.0); TIMEOUT=100
else
  SIM=(-p use_sim_time:=true); SOURCE=tf; START_EXTRA=(); TIMEOUT=90
fi

C1=(-p circle:=C1)
C3=(-p circle:=C3)
OWN=(-p "center:=[0.25,-0.10,0.20]" -p radius:=0.04)

# run_trial TAG LEI VOLTAS  (usa CIRC e EXTRA)
run_trial() {
  local tag=$1 law=$2 laps=$3
  if [ "$MODE" = real ]; then
    read -r -p ">> [$tag] Mao na paragem de emergencia? Enter para correr, Ctrl+C para abortar " _
  fi
  echo "---- $tag: lei=$law voltas=$laps ----"
  pkill -f lw3_record.py 2>/dev/null; pkill -f lite6_velocity/vel_node 2>/dev/null; sleep 1   # sem processos antigos
  python3 lw3_record.py --ros-args "${SIM[@]}" -p source:=$SOURCE "${CIRC[@]}" -p laps:=$laps -p tag:=$tag &
  REC=$!
  sleep 3
  ros2 run lite6_velocity vel_node --ros-args "${SIM[@]}" "${CIRC[@]}" -p law:=$law -p laps:=$laps \
      "${START_EXTRA[@]}" "${EXTRA[@]}" &
  NODE=$!
  for _ in $(seq 1 $TIMEOUT); do kill -0 $REC 2>/dev/null || break; sleep 1; done
  if kill -0 $REC 2>/dev/null; then
    echo "!! [$tag] TIMEOUT: o ensaio nao terminou em ${TIMEOUT}s"; kill -TERM $REC 2>/dev/null
  fi
  # Atencao: processos lancados com & num script nao interativo ignoram SIGINT (Ctrl+C), por isso
  # o vel_node termina-se com SIGTERM e, se for preciso, SIGKILL.
  pkill -TERM -f lite6_velocity/vel_node 2>/dev/null; sleep 1
  pkill -KILL -f lite6_velocity/vel_node 2>/dev/null
  kill -KILL $NODE 2>/dev/null
  wait $NODE 2>/dev/null; wait $REC 2>/dev/null
  sleep 2
}

do_partC()  { CIRC=("${C1[@]}");  EXTRA=(); run_trial sim_C1_closed_3 closed 3
              CIRC=("${OWN[@]}"); EXTRA=(); run_trial sim_propria_closed_3 closed 3
              CIRC=("${C3[@]}");  EXTRA=(); run_trial sim_C3_closed_3 closed 3; }
do_E1()     { CIRC=("${C1[@]}");  EXTRA=(); run_trial sim_E1_C1_open_5 open 5
              CIRC=("${C1[@]}");  EXTRA=(); run_trial sim_E1_C1_closed_5 closed 5; }
# kp com .0: o ROS le '1' como inteiro e o parametro e real
do_E2()     { CIRC=("${C1[@]}")
              for kp in 1.0 5.0 20.0 40.0; do for dt in 0.02 0.05 0.1; do
                EXTRA=(-p kp:=$kp -p dt:=$dt); run_trial "sim_E2_kp${kp}_dt${dt}" closed 3
              done; done; }
do_E3()     { CIRC=("${C1[@]}");  EXTRA=(); run_trial sim_E3_C1_ik_3 ik 3
              CIRC=("${C3[@]}");  EXTRA=(-p qdot_max:=3.0 -p sigma_min:=0.0); run_trial sim_E3_C3_ik_3 ik 3; }
do_C3sing() { CIRC=("${C3[@]}");  EXTRA=(-p qdot_max:=2.0); run_trial sim_C3_singular closed 3; }
# FBX (opcional, so robo real): opcoes extra do no, ex.  FBX="-p fb_ramp:=1.0 -p fb_vmax:=0.03 -p fb_wmax:=0.1"
FBX=${FBX-"-p integrate:=true -p too_fast_ticks:=4 -p fb_ramp:=1.0 -p delay:=0.15 -p kp:=1.0 -p lag_max:=0.6"}   # por defeito no robo: joint_states a ~10 Hz
FBX_ARR=($FBX)
do_R1()     { CIRC=("${C1[@]}");  EXTRA=("${FBX_ARR[@]}"); run_trial R1_C1_closed_3 closed 3; }
do_R2()     { CIRC=("${OWN[@]}"); EXTRA=("${FBX_ARR[@]}"); run_trial R2_propria_closed_3 closed 3; }
do_R3()     { CIRC=("${C3[@]}");  EXTRA=("${FBX_ARR[@]}"); run_trial R3_C3_closed_3 closed 3; }
do_R4()     { CIRC=("${C1[@]}");  EXTRA=("${FBX_ARR[@]}"); run_trial R4_C1_open_5 open 5; }
do_R5()     { CIRC=("${C1[@]}");  EXTRA=("${FBX_ARR[@]}"); run_trial R5_C1_closed_5 closed 5; }
do_real()   { do_R1; do_R2; do_R3; do_R4; do_R5; }
# so um ensaio curto de diagnostico (1 volta, C1, malha fechada)
do_realdiag() { CIRC=("${C1[@]}");  EXTRA=("${FBX_ARR[@]}"); run_trial Rdiag_C1_closed_1 closed 1; }

case "$SET" in
  sim_partC) do_partC ;;  sim_E1) do_E1 ;;  sim_E2) do_E2 ;;  sim_E3) do_E3 ;;
  sim_C3singular) do_C3sing ;;  real) do_real ;;  real_diag) do_realdiag ;;  real_R1) do_R1 ;;  real_R2) do_R2 ;;  real_R3) do_R3 ;;  real_R4) do_R4 ;;  real_R5) do_R5 ;;
  sim_all) do_partC; do_E1; do_E2; do_E3; do_C3sing ;;
esac
echo; echo "==== resumo (results/summary.csv) ===="; column -s, -t results/summary.csv 2>/dev/null || cat results/summary.csv
