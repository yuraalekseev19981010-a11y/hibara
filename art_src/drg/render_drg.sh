#!/bin/bash
# $1 stage, $2 digit, $3 size cells, $4 D, $5 fly(1/0)
R=${RENDER_SPRITES:-render_sprites.py}   # скрипт из навыка blender-hibara
B=$(dirname "$0")/$1_drg.blend; O=/tmp/spr/drg_$1; rm -rf $O
C="--size $3 --size-axis x --anchor Center --D $4 --samples 24"
python3 -I $R --input $B --out $O --name "drg$2w_{i}" --actions Walk --frames 8 $C
python3 -I $R --input $B --out $O --name "drg$2s_{i}" --actions Stand --frames 1 $C
python3 -I $R --input $B --out $O --name "drg$2o_{i}" --actions StandOpen --frames 1 $C
python3 -I $R --input $B --out $O --name "drg$2z_{i}" --actions Sleep --frames 1 $C --hide "Eye*"   # во сне глаза закрыты
if [ "$5" = "1" ]; then
python3 -I $R --input $B --out $O --name "drg$2f_{i}" --actions Fly --frames 8 $C
python3 -I $R --input $B --out $O --name "drg$2b_{i}" --actions FlyOpen --frames 1 $C
fi
