#!/bin/sh

script_dir=$(dirname "$0")
exec python3 "$script_dir/dino_math_control.py" \
    --config "$script_dir/c270_640x480.json" \
    --max-frame-age 0.75 "$@"
