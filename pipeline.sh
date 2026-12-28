set -e
run() { f="$4/$(echo $1 | tr -d '=' | tr ',' '_')_lr$3_s$2.pkl"; [ -f "$f" ] && return 0; python3 train.py "$1" "$2" 2000000 "$3" "$4" > "$4/$(echo $1 | tr '=,' '__')_lr$3_s$2.log" 2>&1; }
export -f run
# Stage A: fixed-K sweep on tuning seeds
for k in 200 400 800 1500; do for s in 100 101 102; do echo "g=fix$k,c=1 $s 0.0003 runsA"; done; done | xargs -P 2 -L 1 bash -c 'run $0 $1 $2 $3'
[ -f results2/best_k.txt ] || python3 select_k.py > results2/select_k.log 2>&1
K=$(cat results2/best_k.txt)
CELLS="g=fix3000,c=0 g=fix3000,c=1 g=fix$K,c=0 g=fix$K,c=1 g=var,c=0 g=var,c=1 g=fix$K,c=1,d=2 g=var,c=1,r=0.05"
# Stage B: factorial + controls, 10 seeds, lr 3e-4
for c in $CELLS; do for s in 0 1 2 3 4 5 6 7 8 9; do echo "$c $s 0.0003 runsB"; done; done | xargs -P 2 -L 1 bash -c 'run $0 $1 $2 $3'
echo B_DONE > results2/B_DONE
# Stage C: lr robustness, 6 factorial cells, 5 seeds, lr 1e-3
for c in g=fix3000,c=0 g=fix3000,c=1 g=fix$K,c=0 g=fix$K,c=1 g=var,c=0 g=var,c=1; do for s in 0 1 2 3 4; do echo "$c $s 0.001 runsC"; done; done | xargs -P 2 -L 1 bash -c 'run $0 $1 $2 $3'
echo C_DONE > results2/C_DONE
