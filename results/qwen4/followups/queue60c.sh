cd ~/Desktop/kvq; . ./qlib.sh; export MEMMAX=32G
for L in 24576 32768; do [ -s r51/rep_bf16_$L.md ] || qr $D60 r51/bf16_L$L.log kvs_eval.py --dtype bfloat16 --head-bf16 --freeze-selection --freeze-routing --model $M --text moby_tail.txt --seq-len $L --windows 1 --configs "$(cat cfgs_Q4_long.txt)" --report r51/rep_bf16_$L.md; done
