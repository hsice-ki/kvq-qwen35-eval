cd ~/Desktop/kvq; . ./qlib.sh
for dc in 0 8; do
 for L in 4096 8192; do B=4; [ $L = 8192 ] && B=2
 [ -s r53/hard_${L}_d$dc.md ] || qr $D50 r53/hard_${L}_d$dc.log kvs_passkey.py --model $M --text moby_tail.txt --lengths $L --depths 0.1,0.3,0.5,0.7,0.9 --trials 10 --hard --decoys $dc --batch $B --configs "$(cat cfgs_Q4_fin4.txt)" --report r53/hard_${L}_d$dc.md
 done
done
