#!/bin/bash
# usage: qa_render.sh <repo> <logdir> <start> <end> <clip_dir> [<clip_dir> ...]
# Renders the frame range of each prepared clip with Blender ($HOOPSIM_BLENDER or `blender`),
# one process per clip, started after the previous clip finishes auto-exposure metering.
R=$1; L=$2; A=$3; B=$4; shift 4
BL=(${HOOPSIM_BLENDER:-blender})
mkdir -p "$L"
for c in "$@"; do
  n=$(basename "$c")
  (cd "$R" && "${BL[@]}" -b --factory-startup -noaudio --python-exit-code 1 -P hoopsim/render/blender_main.py -- "$R/$c" --stage rgb --frame-start "$A" --frame-end "$B" > "$L/$n.log" 2>&1; echo "$n exit=$?") &
  until grep -q "Saved:.*rgb_" "$L/$n.log" 2>/dev/null || ! kill -0 $! 2>/dev/null; do sleep 5; done
done
wait
