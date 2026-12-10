cd ~/Desktop/kvq; . ./qlib.sh
for dc in 0 8; do
 [ -s r53/hard_4096_d$dc.md ] || qr $D50 r53/hard_4096_d$dc.log kvs_passkey.py --model $M --text moby_tail.txt --lengths 4096 --depths 0.1,0.3,0.5,0.7,0.9 --trials 10 --hard --decoys $dc --batch 4 --configs "$(cat cfgs_Q4_fin4.txt)" --report r53/hard_4096_d$dc.md
 [ -s r53/hard_8192_d$dc.md ] || qr $D50 r53/hard_8192_d$dc.log kvs_passkey.py --model $M --text moby_tail.txt --lengths 8192 --depths 0.1,0.3,0.5,0.7,0.9 --trials 10 --hard --decoys $dc --batch 2 --configs "$(cat cfgs_Q4_fin4.txt)" --report r53/hard_8192_d$dc.md
done
[ -s r54/arc.md ] || qr $D50 r54/arc.log kvs_mc.py --model $M --arc data/arc/ARC-Easy/test-00000-of-00001.parquet --n 1000 --batch 32 --configs "$(cat cfgs_Q4_fin3.txt)" --report r54/arc.md
