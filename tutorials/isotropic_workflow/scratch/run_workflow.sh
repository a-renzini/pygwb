#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# The small bootstrap only selects the target interpreter. Remaining options
# are parsed by prepare_workflow.py; it never accepts --submit.
if [[ $# -eq 0 || $1 == -h || $1 == --help ]]; then
    printf '%s\n' \
        'Usage: bash run_workflow.sh --env-prefix PREFIX --work-dir NEW_DIRECTORY [options]' \
        '  --scratch-root DIR  Base for relative paths (default: /scratch/$(id -un))' \
        '  --env-prefix PREFIX Absolute path, or relative to --scratch-root' \
        '  --work-dir DIR      New absolute path, or relative to --scratch-root' \
        '  --config FILE   Template INI (default: example.ini beside this script)' \
        '  --prepare-only  Stage inputs/config/wrappers without querying flags' \
        'The environment, source, and work directory must be on worker-visible /scratch.' \
        'Without --prepare-only, science flags/vetoes are queried and submit files generated.' \
        'This script never submits Condor jobs or creates/renews credentials.'
    exit 0
fi
scratch_root="/scratch/$(id -un)"
env_prefix=
args=("$@")
while [[ $# -gt 0 ]]; do
    if [[ $1 == --scratch-root ]]; then
        [[ $# -ge 2 && -n $2 ]] || { echo '--scratch-root requires a value.' >&2; exit 2; }
        scratch_root=$2; shift 2
    elif [[ $1 == --env-prefix ]]; then
        [[ $# -ge 2 && -n $2 ]] || { echo '--env-prefix requires a value.' >&2; exit 2; }
        env_prefix=$2; shift 2
    else
        shift
    fi
done
[[ $scratch_root == /* ]] || { echo '--scratch-root must be absolute.' >&2; exit 2; }
scratch_root=$(realpath -m -- "$scratch_root")
case "$scratch_root" in
    /scratch/*) ;;
    *) echo '--scratch-root must be a user/project directory below /scratch.' >&2; exit 2 ;;
esac
if [[ -n $env_prefix && $env_prefix != /* ]]; then
    env_prefix="$scratch_root/$env_prefix"
fi
[[ -n $env_prefix && -x $env_prefix/bin/python ]] || {
    echo 'Specify --env-prefix with an existing scratch Conda environment.' >&2; exit 2;
}
export PYTHONDONTWRITEBYTECODE=1
exec "$env_prefix/bin/python" -B "$script_dir/prepare_workflow.py" "${args[@]}"
