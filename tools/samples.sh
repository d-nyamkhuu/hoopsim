#!/bin/bash
# Regenerate out/samples locally.
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
rm -rf out/samples; mkdir -p out/samples
A=(-m hoopsim generate --out out/samples/a_broadcast_arena --seed 101 --duration 8 --quality draft --camera broadcast_main --env arena --start halfcourt --outcomes make_three,block,dunk)
B=(-m hoopsim generate --out out/samples/b_director_gym --seed 202 --duration 8 --quality draft --camera director --env gym --start transition --outcomes steal_pass,make_layup)
D=(-m hoopsim dataset --out out/samples/dataset_n3 --n 3 --duration 3 --quality preview --seed 300)
$PY "${A[@]}" > out/samples/a.log 2>&1
$PY "${B[@]}" > out/samples/b.log 2>&1
$PY "${D[@]}" > out/samples/d.log 2>&1
grep -h "done in\|failed\|Error" out/samples/*.log | tail -8
for c in out/samples/a_broadcast_arena out/samples/b_director_gym out/samples/dataset_n3/clips/*; do
  echo "== $c $($PY tools/verify_labels.py $c 2>&1 | grep -E 'ALL OK|PROBLEMS')"
done
$PY tools/contact_sheet.py out/samples out/samples/contact_sheet.jpg
echo SAMPLES_FINISHED
