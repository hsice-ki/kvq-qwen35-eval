cd ~/Desktop/kvq; . ./qlib.sh
# 51: chunked indexer equal to original (compare with q4diag/routing.log), then 24K and 32K
[ -s r51/rep_eq8k.md ] || qr $D60 r51/eq8k.log kvs_eval.py --dtype float32 --head-bf16 --freeze-routing --model $M --text chunks/moby_4.txt --seq-len 8192 --windows 1 --configs "$(cat cfgs_Q4_e2e.txt)" --report r51/rep_eq8k.md
for L in 24576 32768; do [ -s r51/rep_$L.md ] || qr $D60 r51/L$L.log kvs_eval.py --dtype float32 --head-bf16 --freeze-selection --freeze-routing --model $M --text moby_tail.txt --seq-len $L --windows 1 --configs "$(cat cfgs_Q4_long.txt)" --report r51/rep_$L.md; done
# 52+55: indexer key formats over 8 chunks
for n in moby_0 moby_1 moby_2 moby_3 mix_0 mix_1 mix_2 mix_3; do for f in base q4_0 nvfp4 mxfp4; do X=""; [ $f != base ] && X="--idx-fmt $f"
 [ -s r55/rep_${n}_$f.md ] || qr $D60 r55/${n}_$f.log kvs_eval.py --dtype float32 --head-bf16 --freeze-routing $X --model $M --text chunks/$n.txt --seq-len 8192 --windows 1 --configs "$(cat cfgs_Q4_fin3.txt)" --report r55/rep_${n}_$f.md; done; done
# 54: HellaSwag 1000
[ -s r54/hs.md ] || qr $D60 r54/hs.log kvs_mc.py --model $M --hs data/hs/data/validation-00000-of-00001.parquet --n 1000 --batch 32 --configs "$(cat cfgs_Q4_fin3.txt)" --report r54/hs.md
# 53: 16K passkey
[ -s r53/hard_16384.md ] || qr $D60 r53/hard_16384.log kvs_passkey.py --model $M --text moby_tail.txt --lengths 16384 --depths 0.1,0.3,0.5,0.7,0.9 --trials 6 --hard --batch 1 --configs "$(cat cfgs_Q4_fin4.txt)" --report r53/hard_16384.md
