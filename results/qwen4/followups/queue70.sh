# paired accuracy test (#59): ARC on the 3060, saves per-question predictions
cd ~/Desktop/kvq; . ./qlib.sh; export MEMMAX=32G; mkdir -p r59
[ -s r59/arc.md ] || qr $D60 r59/arc.log kvs_mc.py --model $M --arc data/arc/ARC-Easy/test-00000-of-00001.parquet --n 1000 --batch 32 --configs "$(cat cfgs_Q4_fin3.txt)" --report r59/arc.md --preds r59/arc_preds.json
