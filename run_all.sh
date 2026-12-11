#!/bin/bash
set -e
cd "$(dirname "$0")"
CSV="${1:-data/IMDB Dataset.csv}"

cd src
python prepare.py --csv "$CSV" --out ../cache

for m in cnn lstm gru transformer; do
    mkdir -p ../models/$m
    python tune.py --model $m --base ../configs/${m}_base.json --cache ../cache/imdb.npz \
        --out ../models/$m/tuning.json --config-out ../models/$m/config.json
    python train.py --config ../models/$m/config.json --out ../models/$m --cache ../cache/imdb.npz
done

python make_results.py ../models/cnn ../models/lstm ../models/gru ../models/transformer | tee ../results_summary.md
