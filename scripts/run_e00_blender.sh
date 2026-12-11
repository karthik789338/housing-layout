#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/saferetrofit"

mkdir -p logs

for mesh in models/meshes/*_mesh.json
do
    name=$(basename "$mesh" _mesh.json)

    echo "================================="
    echo "Generating $name"
    echo "================================="

    ./tools/blender/blender \
        --background \
        --factory-startup \
        --python-exit-code 1 \
        --python scripts/build_blender_scene.py \
        -- "$mesh" \
        2>&1 | tee "logs/${name}_blender.log"

done

echo "All Blender models generated."
