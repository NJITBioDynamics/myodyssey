#!/usr/bin/env bash
# Rebuild the data of docs/data.md from the public datasets, one source per call:
#
#   bash scripts/make_data.sh bones-seed <BONES-SEED folder>
#   bash scripts/make_data.sh gait120 <Gait120 folder>
#   bash scripts/make_data.sh ramps <release folder>
#   bash scripts/make_data.sh moissenet <figshare folder>
#   bash scripts/make_data.sh kit <AMASS folder> <SMPL folder>
#   bash scripts/make_data.sh example       # after gait120, ramps and moissenet
#   bash scripts/make_data.sh paper         # after bones-seed, gait120 and ramps
#
# Call it from any folder: the commands run in this repository's folder and write to its studies/, exports/, data/
# (and kit_terrain/). It needs mocap2myo and this repository's Python on PATH, and for kit the hf command, logged in.
# ramps and moissenet use the dataset profiles of the mocap-to-myofullbody clone that mocap2myo was installed from
# (pip install -e), or of the clone in M2M if set. ramps reads the heights and masses of
# sources/vielemeyer/anthropometrics.csv (the article's Table 1), or of a CSV given as its second argument.
# Each source starts from the settings of sources/mocap2myo.env. M2M_ variables set in your shell apply as well.
#
# MAKE_DATA_DRY_RUN=1 prints the commands instead of running them, mocap2myo's with the M2M_ variables they get
# beyond sources/mocap2myo.env.
# To try bones-seed or gait120 on a subset, options after -- are added to each of its mocap2myo import calls. An
# option given there replaces the script's option of the same name, e.g. bones-seed <folder> -- --takes FILE
# imports the takes of FILE for flat ground, boxes and seats alike. Give the paths after -- as absolute paths: the
# commands run in this repository's folder.
# A subset prepares only the splits it has subjects for.

set -euo pipefail

DRY=${MAKE_DATA_DRY_RUN:-0}

usage() {
    grep '^#   bash scripts/make_data.sh' "${BASH_SOURCE[0]}" | cut -c5- >&2
    exit "$1"
}

die() {
    echo "make_data.sh: $*" >&2
    exit 1
}

abs() {  # a path as an absolute one, against the folder the script was called from
    case $1 in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s\n' "$PWD/$1" ;;
    esac
}

word() {  # one word as it would be typed: quoted only where needed
    local re='^[][A-Za-z0-9_./:=,+@%*<>~-]+$'
    if [[ $1 =~ $re ]]; then printf '%s' "$1"; else printf '%q' "$1"; fi
}

show() {  # a command line
    local w line=""
    for w in "$@"; do line+="${line:+ }$(word "$w")"; done
    echo "$line"
}

settings() {  # the M2M_ variables of the environment, one NAME=value per line
    local name
    for name in $(compgen -e | grep '^M2M_' | LC_ALL=C sort || true); do
        echo "$name=$(word "${!name}")"
    done
}

run() {  # run a command, or print it in a dry run (mocap2myo's after the M2M_ settings beyond the shared file)
    if [ "$DRY" != 1 ]; then
        "$@"
        return
    fi
    local pre=""
    if [ "$1" = mocap2myo ]; then pre=$(settings | grep -vxF "$SHARED" | tr '\n' ' ' || true); fi
    echo "$pre$(show "$@")"
}

start_source() {  # a source's settings start from sources/mocap2myo.env
    # shellcheck source=../sources/mocap2myo.env
    source "$MYO/sources/mocap2myo.env"
    if [ "$DRY" = 1 ]; then show source "$MYO/sources/mocap2myo.env"; fi
}

check() {  # check MESSAGE COMMAND...: stop with MESSAGE when COMMAND fails (a dry run only warns)
    local message=$1
    shift
    if "$@" >/dev/null 2>&1; then return 0; fi
    [ "$DRY" = 1 ] || die "$message"
    echo "make_data.sh: $message (dry run: going on)" >&2
}

tools() {  # stop before any work when a command the source needs is missing
    [ "$DRY" = 1 ] && return 0
    local t
    for t in "$@"; do
        case $t in
        mocap2myo) command -v mocap2myo >/dev/null ||
            die "mocap2myo is not on PATH: install mocap-to-myofullbody (its README) and activate its environment" ;;
        python) python -c 'import myodyssey.data.dataset' 2>/dev/null ||
            die "python cannot import myodyssey: activate this repository's environment (README)" ;;
        hf) command -v hf >/dev/null || die "the hf command is missing: pip install huggingface_hub, hf auth login" ;;
        esac
    done
}

clone_of_mocap2myo() {  # the folder of the clone mocap2myo was installed from, if any (with the Python of its command)
    local cmd py
    cmd=$(command -v mocap2myo) || return 0
    py=$(sed -n '1s/^#! *//p' "$cmd")
    local where='import mocap2myo, os; print(os.path.dirname(os.path.dirname(os.path.abspath(mocap2myo.__file__))))'
    # shellcheck disable=SC2086  # the interpreter line may be "/usr/bin/env python3"
    ${py:-python} -c "$where" 2>/dev/null || true
}

profiles() {  # the dataset profiles of mocap-to-myofullbody, in $M2M or in the clone mocap2myo was installed from
    if [ -z "${M2M:-}" ]; then M2M=$(clone_of_mocap2myo); fi
    [ -n "${M2M:-}" ] && [ -d "$M2M/datasets" ] ||
        die "no dataset profiles of mocap-to-myofullbody: install it from a clone (pip install -e) or set M2M to one"
    local p
    for p in "$@"; do check "$M2M/datasets/$p not found: M2M must be a clone of mocap-to-myofullbody" \
        test -f "$M2M/datasets/$p"; done
}

nargs() {  # nargs MIN [MAX] [extra]: the subcommand's number of arguments, and no options after -- unless allowed
    local min=$1 max=$1
    shift
    if [[ ${1:-} =~ ^[0-9]+$ ]]; then max=$1; shift; fi
    [ "${#args[@]}" -ge "$min" ] && [ "${#args[@]}" -le "$max" ] ||
        die "usage: $(grep "^#   bash scripts/make_data.sh $subcommand " "${BASH_SOURCE[0]}" | cut -c5-)"
    [ "${1:-}" = extra ] || [ "${#extra[@]}" -eq 0 ] || die "options after -- are for bones-seed and gait120 only"
}

studies_in() {  # the study folders an import wrote (in a dry run before the import: a placeholder)
    local dirs=("$1"/*/)
    if [ -d "${dirs[0]}" ]; then
        printf '%s\n' "${dirs[@]}"
    elif [ "$DRY" = 1 ]; then
        echo "$1/<study>/"
    else
        die "no study folder in $1: the import found no take"
    fi
}

trials_in() {  # the trials of a study to export (in a dry run before the import: a placeholder)
    if [ "$DRY" = 1 ] && [ ! -f "$1/trials.txt" ]; then echo "<trials.txt>"; else cat "$1/trials.txt"; fi
}

prepared() {  # prepared SOURCE DATASET...: stop unless an earlier subcommand made these datasets
    local source=$1 d
    shift
    for d in "$@"; do
        check "$d/motions.npz is missing: run bash scripts/make_data.sh $source first" test -f "$d/motions.npz"
    done
}

make_bones_seed() (
    nargs 1 extra
    local bones=${args[0]} s n set split studies trials
    check "BONES-SEED folder not found: $bones" test -d "$bones"
    tools mocap2myo python
    start_source
    run mocap2myo import bones-seed "$bones" studies/bones_flat --workers 16 --where content_props=0 \
        --exclude "$MYO/sources/bones_seed/flat_excluded.txt" \
        --calibration-takes "$MYO/sources/bones_seed/calibration.txt" ${extra[@]+"${extra[@]}"}
    studies=$(studies_in studies/bones_flat)
    for s in $studies; do
        n=$(basename "$s")
        run mocap2myo run --dataset "$s/$n.toml" --gpu --to repair
        trials=$(trials_in "$s")
        # shellcheck disable=SC2086  # one word per trial, as $(cat ...) in the recipe
        run mocap2myo export motion "exports/bones_flat/$n" --dataset "$s/$n.toml" $trials
    done
    # the box and seat takes, on their actors' calibrations from the flat-ground studies
    for set in boxes seats; do
        run mocap2myo import bones-seed "$bones" "studies/bones_$set" --workers 16 \
            --takes "$MYO/sources/bones_seed/$set.csv" --calibration-from studies/bones_flat ${extra[@]+"${extra[@]}"}
        studies=$(studies_in "studies/bones_$set")
        for s in $studies; do
            n=$(basename "$s")
            M2M_SCENE_TABLE=$MYO/sources/bones_seed/$set.csv run mocap2myo run --dataset "$s/$n.toml" --gpu --to repair
            M2M_SCENE_TABLE=$MYO/sources/bones_seed/$set.csv run mocap2myo export motion "exports/bones_$set/$n" \
                --dataset "$s/$n.toml"
        done
    done
    for split in train validation test; do
        run python scripts/prepare_dataset.py "data/bones_flat/$split" exports/bones_flat/* \
            --splits docs/splits.json --source bones_seed --split "$split" --workers 16
        run python scripts/prepare_dataset.py "data/bones_boxes/$split" exports/bones_boxes/* \
            --splits docs/splits.json --source bones_seed --split "$split" --workers 16
        run python scripts/prepare_dataset.py "data/bones_seats/$split" exports/bones_seats/* \
            --splits docs/splits.json --source bones_seed_seats --split "$split" --workers 16
    done
)

make_gait120() (
    nargs 1 extra
    local gait=${args[0]} s n split studies
    check "Gait120 not found: $gait" test -e "$gait"
    tools mocap2myo python
    start_source
    run mocap2myo import gait120 "$gait" studies/gait120 --tasks StairAscent StairDescent SlopeAscent SlopeDescent \
        ${extra[@]+"${extra[@]}"}
    export M2M_SCENE_TABLE=$MYO/sources/gait120/scenes.csv M2M_REPAIR_LEG_SEPARATION=1
    studies=$(studies_in studies/gait120)
    for s in $studies; do
        n=$(basename "$s")
        run mocap2myo run --dataset "$s/$n.toml" --gpu --to repair
        run mocap2myo export motion "exports/gait120/$n" --dataset "$s/$n.toml"
    done
    for split in train validation test; do
        run python scripts/prepare_dataset.py "data/gait120/$split" exports/gait120/* \
            --splits docs/splits.json --source gait120 --split "$split" --workers 16
    done
)

make_ramps() (
    nargs 1 2
    local release=${args[0]} csv=${args[1]:-$MYO/sources/vielemeyer/anthropometrics.csv} split
    check "no C3D files in $release/Ref_*/*/: give the folder of the extracted release" \
        compgen -G "$release/Ref_*/*/*.c3d"
    check "no static trials in $release/static_c3d/: extract every archive of the release there" \
        test -d "$release/static_c3d"
    check "anthropometrics CSV not found: $csv" test -f "$csv"
    tools mocap2myo python
    profiles ramp_vielemeyer2026.toml ramp_vielemeyer2026_ramps.toml
    start_source
    export M2M_RAW_DIR=$release M2M_ANTHRO_CSV=$csv
    # Ref01 and Ref02: calibrated on their trials in the lab frame
    export M2M_ROOT=$MYO/studies/ramps/lab_frame
    run mocap2myo run --dataset "$M2M/datasets/ramp_vielemeyer2026.toml" --only read,markers
    run mocap2myo run --dataset "$M2M/datasets/ramp_vielemeyer2026.toml" --only calib \
        Ref01_level_down_05 Ref02_level_down_15
    run mkdir -p studies/ramps/plate_frame/ik
    run cp studies/ramps/lab_frame/ik/Ref0[12]_offsets.npz studies/ramps/plate_frame/ik/
    # the ramp trials in the force plates' frame, the other subjects calibrated on them
    export M2M_ROOT=$MYO/studies/ramps/plate_frame M2M_SCENE_TABLE=$MYO/sources/vielemeyer/scenes.csv
    run mocap2myo run --dataset "$M2M/datasets/ramp_vielemeyer2026_ramps.toml" --to repair
    run mocap2myo export motion exports/ramps --dataset "$M2M/datasets/ramp_vielemeyer2026_ramps.toml"
    for split in train validation test; do
        run python scripts/prepare_dataset.py "data/ramps/$split" exports/ramps \
            --splits docs/splits.json --source vielemeyer_ramps --split "$split" --workers 16
    done
)

make_moissenet() (
    nargs 1
    local raw=${args[0]} split
    local top="$raw/A multimodal dataset of human gait at different walking speeds"
    if [ -d "$top" ]; then raw=$top; fi  # the folder the archive was extracted into
    check "no static trials (<subject>/<subject>_ST.c3d) in $raw: give the extracted figshare folder" \
        compgen -G "$raw/*/*_ST.c3d"
    tools mocap2myo python
    profiles moissenet2019.toml
    start_source
    export M2M_ROOT=$MYO/studies/moissenet2019 M2M_RAW_DIR=$raw
    export M2M_IK_CHART_SWITCH=1 M2M_IK_FLOOR=trial M2M_IK_GPU_RECOVER=1 M2M_REPAIR_LEG_SEPARATION=1
    run mocap2myo run --dataset "$M2M/datasets/moissenet2019.toml" --gpu --to repair
    run mocap2myo export motion exports/moissenet2019 --dataset "$M2M/datasets/moissenet2019.toml"
    for split in train validation test; do
        run python scripts/prepare_dataset.py "data/moissenet2019/$split" exports/moissenet2019 \
            --splits docs/splits.json --source moissenet2019 --split "$split" --workers 16
    done
)

make_kit() (
    nargs 2
    local amass=${args[0]} smpl=${args[1]}
    check "AMASS folder not found: $amass" test -d "$amass"
    check "SMPL folder not found: $smpl" test -d "$smpl"
    tools mocap2myo python hf
    start_source
    run mocap2myo import amass "$amass" studies/kit_calibration --smpl "$smpl" \
        --clips "$MYO/sources/kit/kit_calibration_clips.txt"
    run mocap2myo run --dataset studies/kit_calibration/kit_calibration.toml --only read,markers,calib
    # flat ground: 108 clips
    run mocap2myo import amass "$amass" studies/kit108 --smpl "$smpl" \
        --clips "$MYO/sources/kit/kit108_clips.txt" --calibration-from studies/kit_calibration
    run mocap2myo run --dataset studies/kit108/kit108.toml --gpu --to repair
    run mocap2myo export motion exports/kit108 --dataset studies/kit108/kit108.toml
    run python scripts/prepare_dataset.py data/kit108/test exports/kit108 --workers 16
    # stairs and slopes
    run hf download BioDynamicsLab-NJIT/myodyssey-kit-terrain-scenes kit_terrain_scenes.csv --repo-type dataset \
        --local-dir kit_terrain
    run mocap2myo import amass "$amass" studies/kit_terrain --smpl "$smpl" \
        --clips "$MYO/sources/kit/kit_terrain_clips.txt" --calibration-from studies/kit_calibration
    export M2M_SCENE_TABLE=$MYO/kit_terrain/kit_terrain_scenes.csv
    run mocap2myo run --dataset studies/kit_terrain/kit_terrain.toml --gpu --to repair
    run mocap2myo export motion exports/kit_terrain --dataset studies/kit_terrain/kit_terrain.toml
    run python scripts/prepare_dataset.py data/kit_terrain/test exports/kit_terrain --workers 16
)

make_example() (
    nargs 0
    local split out mirror
    check "exports/gait120 is missing: run bash scripts/make_data.sh gait120 first" compgen -G "exports/gait120/*"
    check "exports/ramps is missing: run bash scripts/make_data.sh ramps first" test -d exports/ramps
    prepared moissenet data/moissenet2019/{train,validation,test}
    tools python
    for split in train validation test; do
        out=$split
        mirror=()
        if [ "$split" = validation ]; then out=val; fi
        # the training set also holds the left-right mirror image of every clip
        if [ "$split" = train ]; then mirror=(--mirror data/moissenet2019/train data/gait120_vielemeyer/train); fi
        run python scripts/prepare_dataset.py "data/gait120_vielemeyer/$split" exports/gait120/* exports/ramps \
            --splits docs/splits.json --source gait120 vielemeyer_ramps --split "$split" --workers 16
        run python scripts/mix_datasets.py "data/example/$out" "data/moissenet2019/$split" \
            "data/gait120_vielemeyer/$split" "${mirror[@]}"
    done
)

make_paper() (
    nargs 0
    prepared bones-seed data/bones_flat/train data/bones_{boxes,seats}/{train,validation}
    prepared gait120 data/gait120/{train,validation}
    prepared ramps data/ramps/{train,validation}
    tools python
    run python scripts/mix_datasets.py data/bones_terrain/train data/bones_flat/train data/bones_boxes/train \
        data/bones_seats/train data/ramps/train data/gait120/train --mirror data/ramps/train data/gait120/train
    run python scripts/mix_datasets.py data/bones_terrain/validation data/bones_boxes/validation \
        data/bones_seats/validation data/ramps/validation data/gait120/validation
)

[ $# -ge 1 ] || usage 2
subcommand=$1
shift
args=()
extra=()
while [ $# -gt 0 ]; do
    if [ "$1" = -- ]; then
        shift
        extra=("$@")
        break
    fi
    args+=("$(abs "$1")")
    shift
done
if [ -n "${M2M:-}" ]; then M2M=$(abs "$M2M"); fi
MYO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$MYO"
# the settings of sources/mocap2myo.env alone (a dry run prints the others)
SHARED=$(
    for name in $(compgen -e | grep '^M2M_' || true); do unset "$name"; done
    # shellcheck source=../sources/mocap2myo.env
    source sources/mocap2myo.env
    settings
)

case $subcommand in
bones-seed) make_bones_seed ;;
gait120) make_gait120 ;;
ramps) make_ramps ;;
moissenet) make_moissenet ;;
kit) make_kit ;;
example) make_example ;;
paper) make_paper ;;
-h | --help | help) usage 0 ;;
*) usage 2 ;;
esac
