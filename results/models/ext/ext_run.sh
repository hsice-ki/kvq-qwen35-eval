#!/bin/sh
# usage: ext_run.sh UUID8 MODELDIR TAG
cd ~/Desktop/kvq; U=$1; M=~/Desktop/models/$2; T=$3; mkdir -p ext_$T
G=$(nvidia-smi -L | grep $U | sed "s/.*UUID: \(GPU-[^)]*\)).*/\1/")
R="env CUDA_VISIBLE_DEVICES=$G flock -w 7200 /tmp/gpu-$U.lock"
ALL=$(cat ext_${T}_all.txt); MC=$(cat ext_${T}_mc.txt)
for L in 32768 65536; do timeout 3000 $R ./venv/bin/python kvs_eval.py --head-bf16 --model $M --text moby.txt --seq-len $L --windows 2 --configs "none+nvfp4/fp8,${ALL#none+nvfp4/fp8,}" --report ext_$T/long_$L.md > ext_$T/long_$L.log 2>&1; done
timeout 5400 $R ./venv/bin/python kvs_passkey.py --head-bf16 --model $M --text moby.txt --lengths 4096,16384,32768 --trials 5 --configs "none,$ALL" --report ext_$T/passkey_easy.md > ext_$T/passkey_easy.log 2>&1
timeout 5400 $R ./venv/bin/python kvs_passkey.py --head-bf16 --model $M --text moby.txt --lengths 4096,16384 --trials 10 --hard --configs "none,$ALL" --report ext_$T/passkey_hard.md > ext_$T/passkey_hard.log 2>&1
timeout 7200 $R ./venv/bin/python kvs_mc.py --head-bf16 --model $M --arc data/arc/ARC-Easy/test-00000-of-00001.parquet --hs data/hs/data/validation-00000-of-00001.parquet --n 500 --configs "$MC" --report ext_$T/mc.md > ext_$T/mc.log 2>&1
for t in wikitext gsm8k; do timeout 3000 $R ./venv/bin/python kvs_eval.py --head-bf16 --model $M --text $t.txt --seq-len 8192 --windows 6 --configs "$ALL" --report ext_$T/dom_$t.md > ext_$T/dom_$t.log 2>&1; done
echo finished > ext_$T/DONE
