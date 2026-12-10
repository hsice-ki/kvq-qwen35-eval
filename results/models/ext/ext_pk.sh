#!/bin/sh
# usage: ext_pk.sh UUID8 MODELDIR TAG
cd ~/Desktop/kvq; U=$1; M=~/Desktop/models/$2; T=$3
G=$(nvidia-smi -L | grep $U | sed "s/.*UUID: \(GPU-[^)]*\)).*/\1/")
R="env CUDA_VISIBLE_DEVICES=$G flock -w 14000 /tmp/gpu-$U.lock"
ALL=$(cat ext_${T}_all.txt)
timeout 5400 $R ./venv/bin/python kvs_passkey.py --head-bf16 --model $M --text moby.txt --lengths 4096,16384,32768 --trials 5 --configs "none,$ALL" --report ext_$T/passkey_easy.md > ext_$T/passkey_easy.log 2>&1
timeout 5400 $R ./venv/bin/python kvs_passkey.py --head-bf16 --model $M --text moby.txt --lengths 4096,16384 --trials 10 --hard --configs "none,$ALL" --report ext_$T/passkey_hard.md > ext_$T/passkey_hard.log 2>&1
timeout 3000 $R ./venv/bin/python kvs_eval.py --head-bf16 --model $M --text moby.txt --seq-len 16384 --windows 4 --configs "$ALL" --report ext_$T/long_16384.md > ext_$T/long_16384.log 2>&1
echo finished > ext_$T/PK_DONE
