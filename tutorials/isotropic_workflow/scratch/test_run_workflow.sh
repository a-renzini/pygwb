#!/usr/bin/env bash
# Generate fresh flag-derived workflow files only; never submit Condor jobs.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
env_prefix=${TEST_ENV_PREFIX:-}
prepare_only=false
token_only=false
show_config=false
auth_mode=normal
auth_option_given=false
usage() {
    printf '%s\n' \
        'Usage: ./test_run_workflow.sh --env-prefix PREFIX [options]' \
        '  --env-prefix PREFIX Absolute path to an existing scratch Conda environment' \
        '                      Required for generation; fallback: TEST_ENV_PREFIX' \
        '  --show-config       Show paths/policy only; no authentication or file generation' \
        '  --prepare-only      Stage paths/inputs/wrappers; no token or flag queries' \
        '  --token-only        Check/get a token only; no environment or workflow needed' \
        '  --refresh-token     Standard htgettoken flow (same as the default)' \
        '  --interactive-token Alias for the standard htgettoken flow' \
        '  --reuse-token       Explicitly reuse an existing file without htgettoken' \
        '  --keytab-token      Advanced Kerberos-only mode; no browser/SSH fallback' \
        'Default: htgettoken -a vault.ligo.org -i igwn with normal login fallback,' \
        '         an explicit private home cache, and --minsecs=3600.' \
        'Overrides: SCRATCH_ROOT, TEST_ENV_PREFIX,' \
        '           TEST_WORK_DIR, TEST_CONFIG_FILE, TEST_AUTH_CACHE_DIR,' \
        '           BEARER_TOKEN_FILE, KRB5_CLIENT_KTNAME, KRB5_KTNAME' \
        'Fresh timestamped scratch work directories; never submits Condor jobs.'
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-prefix)
            [[ $# -ge 2 && -n $2 ]] || { echo '--env-prefix requires a path.' >&2; exit 2; }
            env_prefix=$2; shift ;;
        --show-config) show_config=true ;;
        --prepare-only) prepare_only=true ;;
        --token-only) token_only=true ;;
        --refresh-token|--interactive-token|--reuse-token|--keytab-token)
            [[ $auth_option_given == false ]] || { echo 'Choose only one token-auth option.' >&2; exit 2; }
            auth_option_given=true
            case "$1" in
                --reuse-token) auth_mode=reuse ;;
                --keytab-token) auth_mode=keytab ;;
                *) auth_mode=normal ;;
            esac ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
if [[ $prepare_only == true && ( $token_only == true || $auth_option_given == true ) ]]; then
    echo '--prepare-only must not be combined with token options.' >&2
    exit 2
fi
scratch_root=$(realpath -m -- "${SCRATCH_ROOT:-/scratch/$(id -un)}")
if [[ -n $env_prefix ]]; then
    [[ $env_prefix == /* ]] || { echo '--env-prefix / TEST_ENV_PREFIX must be an absolute path.' >&2; exit 2; }
    env_prefix=$(realpath -m -- "$env_prefix")
fi
run_stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
run_label=${env_prefix##*/}
work_dir=$(realpath -m -- "${TEST_WORK_DIR:-$scratch_root/pygwb_posto4_test/runs/${run_label:-run}-$run_stamp}")
config_file=${TEST_CONFIG_FILE:-$script_dir/example.ini}
credential_home=$(realpath -m -- "$HOME")
auth_cache=$(realpath -m -- "${TEST_AUTH_CACHE_DIR:-$HOME/.cache/igwn-auth}")
uid=$(id -u)
token_file=$(realpath -m -- "${BEARER_TOKEN_FILE:-$auth_cache/bt_u$uid}")
vault_file=$(realpath -m -- "$auth_cache/vt_u$uid")
case "$scratch_root" in /scratch/*) ;; *) echo 'SCRATCH_ROOT must be below /scratch.' >&2; exit 2 ;; esac
case "$env_prefix" in ""|/scratch/*) ;; *) echo 'The test environment must be below /scratch.' >&2; exit 2 ;; esac
case "$work_dir" in /scratch/*) ;; *) echo 'The test work directory must be below /scratch.' >&2; exit 2 ;; esac
case "$token_file" in "$credential_home"/*) ;; *) echo 'Use a bearer file in your private home cache, not scratch or the repository.' >&2; exit 2 ;; esac
case "$auth_cache" in "$credential_home"/*) ;; *) echo 'Credential cache must be a directory below home, not home itself.' >&2; exit 2 ;; esac
case "$vault_file" in "$credential_home"/*) ;; *) echo 'Vault cache resolves outside home; refusing.' >&2; exit 2 ;; esac
printf 'Environment: %s\nConfig: %s\nNew work directory: %s\nToken mode: %s\n' \
    "${env_prefix:-(not selected)}" "$config_file" "$work_dir" "$auth_mode"
if [[ $show_config == true ]]; then
    printf 'Bearer path: %s\nConfiguration only: no authentication or workflow action.\n' "$token_file"
    exit 0
fi
args=(--scratch-root "$scratch_root" --env-prefix "$env_prefix" --work-dir "$work_dir" --config "$config_file")
if [[ $token_only == false ]]; then
    [[ -n $env_prefix ]] || { echo 'Select an existing environment with --env-prefix PREFIX or TEST_ENV_PREFIX.' >&2; exit 2; }
    [[ -x $env_prefix/bin/python ]] || { echo 'The selected environment has no executable bin/python.' >&2; exit 1; }
    for file in run_workflow.sh prepare_workflow.py; do
        [[ -r $script_dir/$file ]] || { printf 'Missing companion: %s\n' "$file" >&2; exit 1; }
    done
    [[ -r $config_file ]] || { echo 'TEST_CONFIG_FILE is not readable.' >&2; exit 1; }
    [[ ! -e $work_dir && ! -L $work_dir ]] || { echo 'Work directory already exists; choose a new TEST_WORK_DIR.' >&2; exit 1; }
fi
if [[ $prepare_only == true ]]; then
    exec /bin/bash "$script_dir/run_workflow.sh" "${args[@]}" --prepare-only
fi
private_file() {
    local file=$1 mode owner
    [[ -f $file && -r $file && -s $file ]] || { echo 'Credential file is missing, empty, or unreadable.' >&2; return 1; }
    owner=$(stat -Lc '%u' -- "$file")
    mode=$(stat -Lc '%a' -- "$file")
    [[ $owner == "$uid" ]] || { echo 'Credential is not owned by the current user.' >&2; return 1; }
    (( (8#$mode & 077) == 0 )) || { echo 'Credential must not be group/world accessible; review its permissions.' >&2; return 1; }
}
# Use this explicit file, not a potentially stale inline bearer inherited from
# a different shell. No credential contents are printed, decoded, or staged.
unset BEARER_TOKEN
export BEARER_TOKEN_FILE="$token_file"
if [[ $auth_mode != reuse ]]; then
    command -v htgettoken >/dev/null 2>&1 || { echo 'htgettoken is unavailable in this login shell.' >&2; exit 1; }
    if [[ -e $token_file || -L $token_file ]]; then private_file "$token_file"; fi
    if [[ -e $vault_file || -L $vault_file ]]; then private_file "$vault_file"; fi
    if [[ $auth_mode == keytab ]]; then
        keytab=${KRB5_CLIENT_KTNAME:-${KRB5_KTNAME:-$HOME/.kerberos/ligo.org.keytab}}
        keytab_path=$(realpath -m -- "${keytab#FILE:}")
        case "$keytab_path" in "$credential_home"/*) ;; *) echo 'The keytab must remain in your home.' >&2; exit 1 ;; esac
        private_file "$keytab_path"
    fi
    umask 077
    install -d -m 700 -- "$auth_cache" "$auth_cache/tmp"
    mkdir -p -- "$(dirname -- "$token_file")"
    token_args=(-a vault.ligo.org -i igwn --minsecs=3600 --vaulttokenfile="$vault_file" --outfile="$token_file")
    status=0
    if [[ $auth_mode == keytab ]]; then
        echo 'Explicit Kerberos-only authentication/cache check.'
        TMPDIR="$auth_cache/tmp" KRB5_KTNAME="FILE:$keytab_path" KRB5_CLIENT_KTNAME="FILE:$keytab_path" \
            htgettoken "${token_args[@]}" --nooidc --nossh || status=$?
    else
        echo 'Standard htgettoken authentication/cache check; follow any normal login instructions.'
        echo 'If a browser URL appears, open the NEW URL in your own browser and complete login/MFA within about two minutes; keep this terminal waiting.'
        # Intentionally do not add --nooidc/--nossh or require a keytab here.
        TMPDIR="$auth_cache/tmp" htgettoken "${token_args[@]}" || status=$?
    fi
    if (( status != 0 )); then
        echo 'htgettoken failed; no science-flag query or workflow generation was attempted.' >&2
        if [[ $auth_mode == normal ]]; then
            echo 'If browser approval timed out, rerun this script with --token-only, complete the NEW login promptly, then rerun the workflow.' >&2
        fi
        exit "$status"
    fi
    chmod 600 -- "$token_file"
    if [[ -f $vault_file ]]; then chmod 600 -- "$vault_file"; fi
fi
if ! private_file "$token_file"; then
    echo 'Provide a usable private home bearer file, or use the normal htgettoken flow.' >&2
    exit 1
fi
printf 'Selected bearer file: %s (contents not displayed)\n' "$token_file"
if [[ $token_only == true ]]; then
    echo 'Token step completed; no science flags queried and no workflow generated or submitted.'
    exit 0
fi
echo 'Generating fresh flags/vetoes with the selected token file; no Condor submission.'
status=0
/bin/bash "$script_dir/run_workflow.sh" "${args[@]}" || status=$?
if (( status != 0 )); then
    printf 'Generation failed; preserve the log at %s/generation.log.\n' "$work_dir" >&2
    echo 'For authorization errors, review audience/scope and retry with normal login in a NEW work directory.' >&2
    exit "$status"
fi
printf 'Workflow generated without submission: %s/workflow/condor\n' "$work_dir"
echo 'The token environment applied only to this script and its child processes.'
