# paired accuracy test (#59): HellaSwag on the 3050
cd ~/Desktop/kvq; . ./qlib.sh; export MEMMAX=32G; mkdir -p r59
[ -s r59/hs.md ] || qr $D50 r59/hs.log kvs_mc.py --model $M --hs data/hs/data/validation-00000-of-00001.parquet --n 1000 --batch 32 --configs "$(cat cfgs_Q4_fin3.txt)" --report r59/hs.md --preds r59/hs_preds.json
