#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
target=3.11
if [[ $# -gt 0 && $1 != -* ]]; then target=$1; shift; fi
env_root="${HOME}/.conda"
env_name_override=
run_checks=true
wheel_override=
wheel_sha_override=
wheel_manifest=
source_ref=HEAD
source_ref_given=false
usage() {
    printf '%s\n' \
        'Usage: bash create_condor_env.sh [3.11|3.12|all] [options]' \
        '  --root DIR   Conda root; prefix becomes DIR/envs/NAME (default: ~/.conda)' \
        '  --name NAME  Override the name for one Python version' \
        '  --skip-test  Skip optional imports/FrameCPP/CLI checks' \
        '  --source-ref REF      Commit/tag to build after environment creation (default: HEAD)' \
        '  --wheel FILE         Reuse a wheel instead of building one' \
        '  --wheel-manifest FILE  Reuse a single/batch build manifest; select this Python' \
        '  --wheel-sha256 HASH  Required SHA256 when --wheel is supplied' \
        'Default: create the locked Conda environment, build pygwb with its Python, then install it.' \
        'Existing prefixes are never overwritten. No workflow or job is submitted.'
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --root) [[ $# -ge 2 && -n $2 ]] || exit 2; env_root=$2; shift 2 ;;
        --name) [[ $# -ge 2 && -n $2 ]] || exit 2; env_name_override=$2; shift 2 ;;
        --skip-test) run_checks=false; shift ;;
        --source-ref) [[ $# -ge 2 && -n $2 ]] || exit 2; source_ref=$2; source_ref_given=true; shift 2 ;;
        --wheel-manifest) [[ $# -ge 2 && -n $2 ]] || exit 2; wheel_manifest=$2; shift 2 ;;
        --wheel) [[ $# -ge 2 && -n $2 ]] || exit 2; wheel_override=$2; shift 2 ;;
        --wheel-sha256) [[ $# -ge 2 && -n $2 ]] || exit 2; wheel_sha_override=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
case "$target" in 3.11|3.12|all) ;; *) usage >&2; exit 2 ;; esac
if [[ -n $wheel_override || -n $wheel_sha_override ]]; then
    [[ -n $wheel_override && $wheel_sha_override =~ ^[0-9A-Fa-f]{64}$ ]] || {
        echo 'Supply --wheel and a 64-character --wheel-sha256 together.' >&2; exit 2;
    }
    [[ $source_ref_given == false ]] || {
        echo 'Choose --source-ref or --wheel, not both.' >&2; exit 2;
    }
fi
if [[ -n $wheel_manifest && ( -n $wheel_override || -n $wheel_sha_override || $source_ref_given == true ) ]]; then
    echo 'Choose --wheel-manifest, --wheel/--wheel-sha256, or --source-ref.' >&2; exit 2
fi
if [[ $target == all && -n $env_name_override ]]; then
    echo '--name requires a single Python version.' >&2; exit 2
fi
if [[ -n $env_name_override && ! $env_name_override =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo 'Invalid environment name.' >&2; exit 2
fi
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
    echo 'These locks support linux-64 only.' >&2; exit 2;
}
env_root=$(realpath -m -- "$env_root")
case "$env_root" in /|/bin|/etc|/usr|/var|/home|/scratch)
    echo 'Choose a user-owned Conda root, not a system or shared top-level directory.' >&2; exit 2 ;;
esac

source_repo=
source_commit=
if [[ -n $wheel_override ]]; then
    wheel_override=$(realpath -m -- "$wheel_override")
    wheel_sha_override=${wheel_sha_override,,}
    [[ -r $wheel_override && $(sha256sum "$wheel_override" | awk '{print $1}') == "$wheel_sha_override" ]] || {
        echo 'The selected pygwb wheel is missing or its SHA256 differs.' >&2; exit 1;
    }
elif [[ -n $wheel_manifest ]]; then
    wheel_manifest=$(realpath -m -- "$wheel_manifest")
    [[ -r $wheel_manifest && -r $script_dir/build_pygwb_wheel.py ]] || {
        echo 'Missing wheel manifest or build_pygwb_wheel.py.' >&2; exit 1;
    }
    manifest_python=$(command -v python3 || command -v python) || {
        echo 'A Python interpreter is needed to inspect the wheel manifest.' >&2; exit 1;
    }
else
    [[ -r $script_dir/build_pygwb_wheel.py ]] || { echo 'Missing build_pygwb_wheel.py.' >&2; exit 1; }
    source_repo=$(git -C "$script_dir" rev-parse --show-toplevel)
    source_commit=$(git -C "$source_repo" rev-parse --verify --end-of-options "$source_ref^{commit}")
    printf 'Source commit to build: %s\n' "$source_commit"
fi
if [[ -n ${CONDOR_ENV_MANAGER:-} ]]; then
    env_manager=$(command -v "$CONDOR_ENV_MANAGER")
elif command -v conda >/dev/null 2>&1; then
    env_manager=$(command -v conda)
elif command -v mamba >/dev/null 2>&1; then
    env_manager=$(command -v mamba)
else
    echo 'Activate a shell with conda or mamba available first.' >&2; exit 1
fi
versions=("$target")
if [[ $target == all ]]; then versions=(3.11 3.12); fi
default_name() {
    case "$1" in
        3.11) echo condor_fix_py311 ;;
        3.12) echo condor_fix_py312 ;;
    esac
}
declare -A manifest_wheels manifest_shas
# Resolve the source once and preflight destinations/artifacts before creating anything.
for version in "${versions[@]}"; do
    variant=py${version/./}
    name=${env_name_override:-$(default_name "$version")}
    prefix="$env_root/envs/$name"
    [[ -r $script_dir/locks/$variant/conda-explicit-linux-64.txt ]] || exit 1
    [[ ! -e $prefix && ! -L $prefix ]] || {
        printf 'Refusing existing prefix: %s; choose --name or --root.\n' "$prefix" >&2; exit 1;
    }
    if [[ -n $wheel_manifest ]]; then
        mapfile -t selected_artifact < <("$manifest_python" -B "$script_dir/build_pygwb_wheel.py" "$version" \
            --resolve-manifest "$wheel_manifest")
        [[ ${#selected_artifact[@]} == 2 ]] || { echo 'Invalid/incompatible wheel manifest.' >&2; exit 1; }
        manifest_wheels[$version]=${selected_artifact[0]}
        manifest_shas[$version]=${selected_artifact[1]}
    fi
done
mkdir -p "$env_root/envs" "$env_root/pkgs" "$env_root/tmp" "$env_root/pip-cache"
export CONDA_PKGS_DIRS="$env_root/pkgs" PIP_CACHE_DIR="$env_root/pip-cache" TMPDIR="$env_root/tmp"
normalize_lock() { awk 'NF && $0 !~ /^#/' "$1" | LC_ALL=C sort; }
for version in "${versions[@]}"; do
    variant=py${version/./}
    name=${env_name_override:-$(default_name "$version")}
    prefix="$env_root/envs/$name"
    lock="$script_dir/locks/$variant/conda-explicit-linux-64.txt"
    printf 'Creating Python %s environment: %s\n' "$version" "$prefix"
    "$env_manager" create --yes --prefix "$prefix" --file "$lock"

    wheel=$wheel_override
    wheel_sha=$wheel_sha_override
    if [[ -n $wheel_manifest ]]; then
        wheel=${manifest_wheels[$version]}
        wheel_sha=${manifest_shas[$version]}
    fi
    if [[ -z $wheel ]]; then
        build_dir="$env_root/wheel-builds/$name-$(date -u +%Y%m%dT%H%M%SZ)-$$"
        "$prefix/bin/python" -B "$script_dir/build_pygwb_wheel.py" "$version" \
            --python "$prefix/bin/python" --source "$source_repo" \
            --ref "$source_commit" --output-dir "$build_dir"
        mapfile -t artifact < <("$prefix/bin/python" -B -c '
import json
from pathlib import Path
import sys
manifest = Path(sys.argv[1])
data = json.loads(manifest.read_text())
print((manifest.parent / data["wheel"]["path"]).resolve())
print(data["wheel"]["sha256"])
' "$build_dir/manifest.json")
        [[ ${#artifact[@]} == 2 ]] || { echo 'Invalid wheel build manifest.' >&2; exit 1; }
        wheel=${artifact[0]}
        wheel_sha=${artifact[1]}
    fi
    [[ -r $wheel && $(sha256sum "$wheel" | awk '{print $1}') == "$wheel_sha" ]] || {
        echo 'The selected/generated wheel is missing or its SHA256 differs.' >&2; exit 1;
    }
    printf 'Installing wheel: %s\nSHA256: %s\n' "$wheel" "$wheel_sha"
    "$prefix/bin/python" -m pip install --no-deps --no-index "$wheel"
    actual=$(mktemp "$env_root/tmp/condor-explicit-$variant.XXXXXX")
    trap 'rm -f -- "$actual"' EXIT
    "$env_manager" list --explicit --md5 --prefix "$prefix" > "$actual"
    if ! diff -u <(normalize_lock "$lock") <(normalize_lock "$actual"); then
        echo 'Installed Conda packages differ from the explicit lock; leaving the environment for diagnosis.' >&2
        exit 1
    fi
    rm -f -- "$actual"
    trap - EXIT
    if [[ $run_checks == true ]]; then
        mkdir -p "$prefix/.tutorial-cache/matplotlib" "$prefix/.tutorial-cache/xdg"
        MPLCONFIGDIR="$prefix/.tutorial-cache/matplotlib" \
        XDG_CACHE_HOME="$prefix/.tutorial-cache/xdg" \
        PYTHONDONTWRITEBYTECODE=1 \
        "$prefix/bin/python" -B "$script_dir/check_environment.py" \
            --expected-python "$version" --prefix "$prefix"
    fi
    printf 'Ready: conda activate %q\n' "$prefix"
done
