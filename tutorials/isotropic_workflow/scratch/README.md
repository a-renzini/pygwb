# Scratch Condor fix: shell command reference

## Quick start

Run on a CIT login/submission host with Conda or Mamba available and
worker-visible scratch storage. Select `3.11` or `3.12` below.

[quick_start.sh](quick_start.sh) bundles the Python 3.11 example into one
script: it creates a scratch environment, builds/installs the wheel, handles
SciToken authorization, and downloads fresh flags/vetoes to generate a workflow.

```bash
bash quick_start.sh
```

Review the settings at the top of the script and `example.ini` first. Its
defaults use the current Unix username and `/scratch/<username>/minor_condor_test/`
for the Conda environment, wheel builds, and runs. Change `PYTHON_VERSION`
or the paths there for another setup. The script stops if an environment
already exists or a step fails; it does not submit Condor jobs.

For a new environment, the manual equivalent with explicitly selected settings
is:

```bash
cd /absolute/path/to/pygwb/tutorials/isotropic_workflow/scratch
PYTHON_VERSION=3.12
export SCRATCH_ROOT="/scratch/$(id -un)"
export TEST_CONDA_ROOT="$SCRATCH_ROOT/my_isotropic_test/conda"
export TEST_ENV_NAME="isotropic_test"
export TEST_CONFIG_FILE="$PWD/example.ini"
ENV_PREFIX="$TEST_CONDA_ROOT/envs/$TEST_ENV_NAME"

bash test_create_condor_env.sh "$PYTHON_VERSION"
bash test_run_workflow.sh --token-only
# Complete any browser login while this terminal waits.
bash test_run_workflow.sh --env-prefix "$ENV_PREFIX" --reuse-token
```

Review `example.ini` and its VDF/notch paths first. If the selected environment
already exists, skip creation and set `ENV_PREFIX` to its actual path.
`PYTHON_VERSION` is used only for creation; workflow generation selects its
interpreter from `--env-prefix`. Each generation selects a new timestamped run
directory.

The creation command above uses the combined build/install route. For an
existing wheel, replace it with the [wheel reuse options](README.md#2-test_create_condor_envsh).
To build wheels independently first, use [build_pygwb_wheel.sh](README.md#1-build_pygwb_wheelsh).
For an existing bearer, the [token options](README.md#3-test_run_workflowsh)
explain how to skip htgettoken.

Generation prints the new workflow directory and does not submit Condor jobs.
See the [submission instructions](../README.md#7-submit-manually-only-when-ready)
for the next step.

## Shell entry points

This reference covers the three user-facing shell entry points for the
**scratch Condor fix**, using Python 3.11 or 3.12 on CIT. Run them
from this directory. The commands invoke the companion Python helpers
internally; you do not need to run those helpers yourself.

| Entry point | Purpose |
| --- | --- |
| [build_pygwb_wheel.sh](build_pygwb_wheel.sh) | Independently build a wheel for one or both versions |
| [test_create_condor_env.sh](test_create_condor_env.sh) | Create a scratch environment and install a built or existing wheel |
| [test_run_workflow.sh](test_run_workflow.sh) | Obtain/reuse a SciToken, stage inputs, and generate a workflow |

For deployment details, input provenance, submission, and result copying,
use the [complete walkthrough](../README.md). For authorization details,
use [SCITOKENS.md](SCITOKENS.md). The
[container Condor fix](../container/README.md) has a separate deployment tutorial.

## Path selection

The username comes from the current Unix account. Choose a scratch root you
can use and that the intended CIT workers can mount. Environment creation uses
`TEST_CONDA_ROOT` and optional `TEST_ENV_NAME`. Workflow generation uses an
explicit `--env-prefix`, or `TEST_ENV_PREFIX`, independently of those creation
settings. Existing environments and run directories are refused rather than
overwritten.

Wheel building and environment creation default to Python 3.12. Only the wheel
builder accepts `all`. Workflow generation takes an existing environment path
and has no default Python version or inferred environment.

## 1. build_pygwb_wheel.sh

### Options

| Argument / option | Meaning |
| --- | --- |
| `3.11` / `3.12` | Build one wheel; default is `3.12` |
| `all` | Build both wheels from the same source commit |
| `--python PATH` | Existing build interpreter for a single version |
| `--python311 PATH` | Build interpreter for 3.11 in `all` mode |
| `--python312 PATH` | Build interpreter for 3.12 in `all` mode |
| `--source DIR` | Local pygwb Git checkout; defaults to the repository containing these scripts |
| `--ref REF` | Local committed revision; defaults to `HEAD` |
| `--output-dir DIR` | New build directory; defaults to a unique directory below `wheels/builds/` |
| `--show-config` | Inspect paths, commit, and interpreters without building or creating files |
| `-h` / `--help` | Show help |

Build interpreters must already contain `pip`, `setuptools`,
`setuptools-scm`, and `wheel`. They may be separate build environments or
existing environments with these tools. This command does not create
environments or install dependencies. If interpreter paths are omitted,
the builder searches available interpreters and checks their versions.

Use `--python` for a single version, or the two version-specific options
with `all`. Mixing those forms is rejected. Builds include committed source
only, excluding staged and uncommitted changes. The package version comes
from Git. Wheel tags are `cp311-none-linux_x86_64` and `cp312-none-linux_x86_64`.

### Examples

Build both wheels using existing build interpreters:

```bash
WHEEL_ROOT="$PWD/wheels/builds/all_001"
bash build_pygwb_wheel.sh all \
    --python311 /absolute/path/to/build-py311/bin/python \
    --python312 /absolute/path/to/build-py312/bin/python \
    --output-dir "$WHEEL_ROOT"
```

Build just one version:

```bash
bash build_pygwb_wheel.sh 3.12 \
    --python /absolute/path/to/build-py312/bin/python \
    --ref HEAD \
    --output-dir "$PWD/wheels/builds/py312_001"
```

The all-version output contains `manifest.json` plus `py311/` and `py312/`.
Each child contains its own manifest, `SHA256SUMS`,
`build.log`, and `artifacts/*.whl`. Keep manifests and artifacts together.
To reuse an existing batch, skip building and set `WHEEL_ROOT` to its
directory. Generated wheels and build directories are ignored by Git.

## 2. test_create_condor_env.sh

### Options

| Argument / option | Meaning |
| --- | --- |
| `3.11` / `3.12` | Runtime Python version; default is `3.12` |
| `--wheel-manifest FILE` | Reuse a batch or single-version manifest; select the matching wheel and check its tag/hash |
| `--wheel FILE` | Reuse an explicit wheel; requires `--wheel-sha256` |
| `--wheel-sha256 HASH` | Required 64-character SHA256 for `--wheel` |
| `--source-ref REF` | Build a local committed revision after environment creation; defaults to `HEAD` |
| `--skip-test` | Skip optional imports/backend checks; installation and Conda-lock comparison still run |
| `--show-config` | Display selected paths/options without creating an environment or building a wheel |
| `-h` / `--help` | Show help |

Choose one wheel route: `--wheel-manifest`, the `--wheel` /
`--wheel-sha256` pair, or automatic building with optional `--source-ref`.
Explicit source and reuse options cannot be combined.

Conda or Mamba must be available. The launcher creates a new prefix from
the selected explicit Conda lock and installs pygwb with `pip --no-deps
--no-index`. Reusing a manifest skips wheel rebuilding. With no reuse option,
it first creates the environment, builds with that environment's Python,
and then installs the wheel.

### Examples

Reuse the independently prepared batch:

```bash
WHEEL_MANIFEST="$WHEEL_ROOT/manifest.json"
bash test_create_condor_env.sh "$PYTHON_VERSION" \
    --wheel-manifest "$WHEEL_MANIFEST" --show-config
bash test_create_condor_env.sh "$PYTHON_VERSION" \
    --wheel-manifest "$WHEEL_MANIFEST"
```

Alternatively, use the combined create/build/install route:

```bash
bash test_create_condor_env.sh 3.12 --source-ref HEAD
```

These are alternatives. If the selected prefix already exists, skip creation
or select a new `TEST_CONDA_ROOT` / `TEST_ENV_NAME`. Use version-specific
names when creating multiple versions.

## 3. test_run_workflow.sh

### Options

| Argument / option | Meaning |
| --- | --- |
| `--env-prefix PREFIX` | Absolute path to an existing scratch Conda environment; required for generation unless `TEST_ENV_PREFIX` is set |
| Default (no token-authentication flags) | Run normal htgettoken authentication/cache handling, then generate the workflow |
| `--token-only` | Perform only the selected token step; no environment is required and no flags are queried |
| `--reuse-token` | Skip htgettoken and use an existing private bearer file |
| `--refresh-token` | Alias for normal authentication; valid cached authorization may still be reused |
| `--interactive-token` | Alias for normal authentication; allows the usual browser fallback |
| `--keytab-token` | Explicit Kerberos-only authentication with `--nooidc --nossh`; requires an existing private keytab |
| `--prepare-only` | Offline staging of inputs, configuration, and wrappers; no authentication, flags, or DAG generation |
| `--show-config` | Display paths and policy without authentication or file generation |
| `-h` / `--help` | Show help |

The selected prefix supplies `bin/python` and the installed pygwb. This launcher
accepts no positional Python version and does not read `TEST_CONDA_ROOT` or
`TEST_ENV_NAME`. `--env-prefix` takes precedence over `TEST_ENV_PREFIX`.
`--token-only` and `--show-config` can run without selecting an environment.

Choose at most one of `--reuse-token`, `--refresh-token`,
`--interactive-token`, and `--keytab-token`. `--token-only` can be combined
with one of those modes. `--prepare-only` cannot be combined with any token
option.

Normal authentication uses `--minsecs=3600` as the minimum remaining lifetime
for a cached bearer in Vault to be reused. It does not set or extend the
bearer lifetime, and it does not start background renewal. A keytab is
optional in normal mode. Reuse-only checks cover file ownership, permissions,
readability, and nonzero size; they do not establish expiry, audience/scope,
or service acceptance. See [SCITOKENS.md](SCITOKENS.md).

### Examples

Check selected paths:

```bash
bash test_run_workflow.sh --env-prefix "$ENV_PREFIX" --show-config
```

Acquire/reuse authorization first, then generate with the selected bearer:

```bash
bash test_run_workflow.sh --token-only
# Complete any browser login while this terminal waits.
bash test_run_workflow.sh --env-prefix "$ENV_PREFIX" --reuse-token
```

If a private bearer already exists, check its file without invoking htgettoken:

```bash
bash test_run_workflow.sh --token-only --reuse-token
```

For a single authentication-and-generation command:

```bash
bash test_run_workflow.sh --env-prefix "$ENV_PREFIX"
```

For offline staging only, use `--prepare-only`. Each generation or preparation
uses a new work directory; a prepared directory cannot be reused for generation.
VDF/notch and the original/effective INI are staged before fresh DQ-flag/veto
queries. The INI selects `t0` / `tf` and must not contain `custom_job_file`.

## Path and credential settings

These are environment variables for the two `test_*.sh` launchers, not CLI
options. Export them before invocation.

| Variable | Used by | Default / effect |
| --- | --- | --- |
| `SCRATCH_ROOT` | Both | `/scratch/$(id -un)` |
| `TEST_CONDA_ROOT` | Creation | `$SCRATCH_ROOT/pygwb_posto4_test/conda` |
| `TEST_ENV_NAME` | Creation | `condor_fix_test_py311` / `condor_fix_test_py312` |
| `TEST_ENV_PREFIX` | Workflow | Existing absolute scratch prefix when `--env-prefix` is omitted; no inferred default |
| `TEST_WORK_DIR` | Workflow | New `$SCRATCH_ROOT/pygwb_posto4_test/runs/<environment-directory-name>-<UTC>-<PID>` |
| `TEST_CONFIG_FILE` | Workflow | `example.ini` beside the scripts; use an absolute path for your own INI |
| `TEST_AUTH_CACHE_DIR` | Workflow | `$HOME/.cache/igwn-auth` |
| `BEARER_TOKEN_FILE` | Workflow | `$TEST_AUTH_CACHE_DIR/bt_u<UID>` |
| `KRB5_CLIENT_KTNAME` / `KRB5_KTNAME` | Keytab mode | Select an existing keytab; first variable takes precedence, then `$HOME/.kerberos/ligo.org.keytab` |

Select custom workflow inputs through the INI and its path:

```bash
export TEST_CONFIG_FILE="/absolute/path/to/config.ini"
export TEST_WORK_DIR="$SCRATCH_ROOT/my_isotropic_test/runs/run_001"
bash test_run_workflow.sh --env-prefix "$ENV_PREFIX" --show-config
```

Set `data_quality.veto_definer` and `pygwb_pipe.notch_list_path` in that INI.
Relative input paths are resolved against the INI's directory. Environments,
installed pygwb, and work directories must resolve under worker-visible
`/scratch`. Credentials stay in private home files, outside scratch and Git.
Scripts export the token path only to their own child processes.

## After generation

These launchers generate files without submitting Condor jobs. The DAG is
`<WORK_DIR>/workflow/condor/pygwb_dagman.submit`, despite its `.submit` suffix.
Follow the [submission and completion instructions](../README.md#7-submit-manually-only-when-ready)
before manually submitting. Copy completed results to home as described there.

`create_condor_env.sh` and `run_workflow.sh` are lower-level entry points
with separate CLI arguments, documented in the complete walkthrough.
