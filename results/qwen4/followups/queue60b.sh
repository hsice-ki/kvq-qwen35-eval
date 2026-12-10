cd ~/Desktop/kvq; . ./qlib.sh; export MEMMAX=32G
for L in 24576 32768; do mv r51/L$L.log r51/L${L}_oom1.log 2>/dev/null; [ -s r51/rep_$L.md ] || qr $D60 r51/L$L.log kvs_eval.py --dtype float32 --head-bf16 --freeze-selection --freeze-routing --model $M --text moby_tail.txt --seq-len $L --windows 1 --configs "$(cat cfgs_Q4_long.txt)" --report r51/rep_$L.md; done
