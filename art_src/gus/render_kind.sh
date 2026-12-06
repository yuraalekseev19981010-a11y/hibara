#!/bin/bash
# $1 kind blend prefix, $2 sprite prefix, $3 size closed, $4 size open
R=${RENDER_SPRITES:-render_sprites.py}   # скрипт из навыка blender-hibara
HEAD="HeadCapsule,Labrum,Jaw*,Antenna*,Ocellus*,Mouth*,MouthTooth*,HeadHorn*"
B=$(dirname "$0")/$1_game.blend; BO=$(dirname "$0")/$1_game_open.blend; O=/tmp/spr/k_$2
rm -rf $O
python3 -I $R --input $B --out $O --view topdown --name "$2_b{i}" --actions Crawl --frames 8 --hide "$HEAD" --size $3 --size-axis x --shading keep --samples 32
python3 -I $R --input $B --out $O --view topdown --name "$2_b8" --frame 0 --hide "$HEAD" --size $3 --size-axis x --shading keep --samples 32
python3 -I $R --input $B --out $O --view topdown --name "$2_h" --frame 0 --only "$HEAD" --anchor Neck --size $3 --size-axis x --shading keep --samples 48
python3 -I $R --input $BO --out $O --view topdown --name "$2_h1" --frame 0 --only "$HEAD" --anchor Neck --size $4 --size-axis x --shading keep --samples 48
