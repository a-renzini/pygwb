# Isotropic workflow: scratch and container Condor fixes

Start with the [scratch quick start](scratch/README.md#quick-start) for
commands to create an environment, arrange SciToken authorization, and generate a workflow.
The [quick_start.sh example](scratch/quick_start.sh) runs those steps for Python 3.11;
review its settings and the INI before running it. It generates files without submission.

Choose the deployment method before using its configuration and commands.

| Method | Execution layout | Documentation |
| --- | --- | --- |
| Scratch Condor fix | A shared `/scratch` environment, source, inputs, and outputs on CIT | [Complete walkthrough](#scratch-condor-fix) and [quick test commands](README.md#quick-test-launchers) |
| Container Condor fix | A container image with a file-transfer deployment | [Container tutorial reference](container/README.md) |

This directory's executable examples implement the **scratch Condor fix**.
The container method has a separate tutorial reference in `container/README.md`;
its image and execution setup are not supplied by the scratch
scripts. This README contains the complete walkthrough and input source record.
The [scratch shell command reference](scratch/README.md) explains the three
shell entry points for wheel builds, environment creation, and SciToken/workflow
generation, including option defaults, path overrides, and usage examples.
[SCITOKENS.md](scratch/SCITOKENS.md) is the detailed authentication reference.

## Scratch Condor fix

This walkthrough targets the CIT local pool using Python 3.11 or 3.12.
The environment, installed pygwb source, inputs, and outputs must be visible
to the selected workers under `/scratch`. Home visibility on the login node
does not establish worker visibility.

It covers environment creation, fresh flag/veto queries, workflow generation,
and separate manual submission. All commands and validation records in this
walkthrough belong to the scratch method.

### Stages and ordering

| Stage | Action |
| --- | --- |
| Wheel preparation | Independently build wheels for both versions, or select an existing batch/single build manifest |
| Runtime setup | Create the selected locked Conda environment on shared scratch and install its matching wheel |
| Authorization | Obtain/reuse a bearer on the login node and select its file path |
| Workflow generation | Stage the original/effective INI, VDF, and notch first; then download DQ flags/vetoes and generate the DAG/submit files |
| Execution | Submit manually, then check DAG completion and analysis products |
| Copy results | Copy the completed run directory to a new home destination on the same server |

The wheel build tools can live in separate build environments. They do not
have to be the final analysis environments. Authorization is independent of
both; arrange it near the flag-download step. The tutorial launchers generate
workflow files without automatic submission or automatic result copying.

### 1. Prepare the checkout and choose your own paths

Use a checkout containing the companion files in:

```text
tutorials/isotropic_workflow/
├── README.md                 # this guide: scratch and container entry points
├── container/
│   └── README.md            # link to the container tutorial
└── scratch/
    ├── README.md              # shell entry points and option reference
    ├── quick_start.sh          # combined example launcher (Python 3.11)
    ├── SCITOKENS.md           # detailed scratch authentication reference
    ├── build_pygwb_wheel.sh
    ├── build_pygwb_wheel.py
    ├── create_condor_env.sh
    ├── test_create_condor_env.sh
    ├── test_run_workflow.sh
    ├── check_environment.py
    ├── run_workflow.sh
    ├── prepare_workflow.py
    ├── environment-py311.yml
    ├── environment-py312.yml
    ├── example.ini
    ├── inputs/
    │   ├── example_vdf.xml
    │   └── notch.txt
    ├── locks/                 # separate py311 and py312 snapshots
    └── wheels/                # generated standalone builds; ignored by Git
```

This page is the complete scratch walkthrough. For the short default test
commands, see [Quick test launchers](README.md#quick-test-launchers); detailed token
behavior is covered in [SCITOKENS.md](scratch/SCITOKENS.md).
Use a Git checkout containing the scripts, locks, and inputs listed above.
Build wheels independently and reuse their manifest, or choose the optional
combined build/install route. No prebuilt wheel needs to be added to Git.

On your CIT login/submission host, set the paths below. Replace `PYGWB_REPO`
with your own checkout location:

```bash
PYGWB_REPO="/absolute/path/to/your/pygwb"
TUTORIAL_DIR="$PYGWB_REPO/tutorials/isotropic_workflow/scratch"
CONFIG_FILE="$TUTORIAL_DIR/example.ini"
SCRATCH_ROOT="/scratch/$(id -un)"
PYTHON_VERSION="3.11"
ENV_NAME="isotropic_py311"
ENV_PREFIX="$SCRATCH_ROOT/isotropic_conda/envs/$ENV_NAME"
WORK_DIR="$SCRATCH_ROOT/isotropic_workflow_001"
```

CIT users have different Unix usernames. `$(id -un)` selects the current Unix
account, not an email address or the tutorial author's account. You may instead
set `SCRATCH_ROOT` to another absolute directory below `/scratch` that you are
authorized to use and that the intended workers can mount.

These shell variables are used explicitly in the low-level commands below:
pass `SCRATCH_ROOT` through `--root` or `--scratch-root` as shown. The optional
`test_*.sh` launchers additionally read `SCRATCH_ROOT` / `TEST_*` environment
overrides; see their separate quick-start instructions.

The workflow launcher supports both forms:

- Absolute `--env-prefix` / `--work-dir`: used as supplied.
- Relative `--env-prefix` / `--work-dir`: resolved below `--scratch-root`, which
  defaults to `/scratch/<current Unix username>` if omitted.

A chosen path does not grant filesystem permission or create a worker mount.
Do not use another user's directory as an assumed shared deployment.

### 2. Prepare wheels and create the runtime environment

#### Independent wheel preparation

Use existing CPython 3.11 and 3.12 interpreters with `pip`, `setuptools`,
`setuptools-scm`, and `wheel` available. These may be dedicated build
environments, or previously created environments containing the locked tools.
The wheel helper does not create Conda environments or install build tools.

From the scratch tutorial directory, build both wheels from the same commit:

```bash
cd "$TUTORIAL_DIR"
WHEEL_ROOT="$HOME/pygwb_wheel_builds/all_001"

bash build_pygwb_wheel.sh all \
    --python311 /absolute/path/to/build-py311/bin/python \
    --python312 /absolute/path/to/build-py312/bin/python \
    --output-dir "$WHEEL_ROOT"
```

The helper resolves `--ref` once (default: committed `HEAD`) and builds
that same commit for all versions. Staged/uncommitted source changes are not
included. It preflights all interpreters/tools before building. Add
`--show-config` to inspect the plan without creating files. Build failures
are retained and existing output directories are refused.

The output is:

```text
<WHEEL_ROOT>/
├── manifest.json              # batch index for both versions
├── py311/manifest.json        # interpreter, source, tools, artifact hash
├── py311/artifacts/*.whl
├── py312/manifest.json
└── py312/artifacts/*.whl
```

Each child also keeps `build.log` and `SHA256SUMS`. Filenames and internal
metadata use matching tags:

| Python | Wheel filename |
| --- | --- |
| 3.11 | `pygwb-<version>-cp311-none-linux_x86_64.whl` |
| 3.12 | `pygwb-<version>-cp312-none-linux_x86_64.whl` |

The package version is derived from Git by setuptools-scm. These scratch
artifacts intentionally target the selected CPython minor version on Linux
x86_64. The contents remain pure Python, so the ABI field is `none`.

For just one version, the existing single-wheel command remains available:

```bash
bash build_pygwb_wheel.sh 3.12 \
    --python /absolute/path/to/build-py312/bin/python \
    --output-dir "$HOME/pygwb_wheel_builds/py312_001"
```

To reuse previously built wheels, skip the build command and set
`WHEEL_ROOT` to the saved batch directory. Keep its child manifests and
artifacts together. The manifests record the source commit, build-tool
versions, compatible Python, paths, and hashes.

#### Install an existing wheel into a new runtime environment

Make Conda or Mamba available in the login shell. Pass the batch manifest:

```bash
bash create_condor_env.sh "$PYTHON_VERSION" \
    --root "$SCRATCH_ROOT/isotropic_conda" \
    --name "$ENV_NAME" \
    --wheel-manifest "$WHEEL_ROOT/manifest.json"
```

The script selects the matching Python entry, checks the manifest, actual
wheel metadata and SHA256 before creating an environment, then installs the
wheel into the new locked prefix with `pip --no-deps --no-index`. It does
not rebuild the artifact. A manifest for one Python version cannot select
another version's wheel.

The shorter test launcher accepts the same manifest:

```bash
./test_create_condor_env.sh 3.12 --show-config \
    --wheel-manifest "$WHEEL_ROOT/manifest.json"
./test_create_condor_env.sh 3.12 \
    --wheel-manifest "$WHEEL_ROOT/manifest.json"
```

Either command accepts a child `py312/manifest.json` as well as the batch
index. The lower-level installer can create both runtime environments:

```bash
bash create_condor_env.sh all \
    --root "$SCRATCH_ROOT/isotropic_conda" \
    --wheel-manifest "$WHEEL_ROOT/manifest.json"
```

Existing prefixes are refused. Choose a new root or name for another setup;
do not move a completed Conda environment from home to scratch by copying it.

The readable YAMLs and explicit locks pin all Conda packages, including the
build tools, to exact versions/builds; explicit files also record artifact
URLs/checksums. The selected wheel manifest pins the project source/artifact.
Reproduction therefore needs both the Conda lock and the wheel manifest.
See [Conda's explicit-file specification](https://conda.org/learn/specifications/exchange/text-spec/).

#### Optional combined build-and-install route

For convenience, omitting all reuse options keeps the existing combined
route: create the locked environment, use its Python to build a wheel, then
install it. `--source-ref REF` selects a locally available commit/tag.
Automatic build records are retained under
`<Conda-root>/wheel-builds/<environment-name>-<UTC>-<PID>/`.

Alternatively, `--wheel FILE --wheel-sha256 HASH` reuses an explicit
artifact without a manifest. Choose one of `--wheel-manifest`,
`--wheel/--wheel-sha256`, or the build route with `--source-ref`.
`--skip-test` skips optional imports/backend checks, while installation
and Conda-lock comparison still run.

With no lower-level `--root`, prefixes default to
`~/.conda/envs/<name>`. The defaults are `condor_fix_py311` and
`condor_fix_py312`. The shared-scratch
walkthrough and test launcher explicitly choose scratch locations instead.

Generated wheels are ignored by Git and need not be added. The historical
`1.5.2.dev16` artifact is not a prerequisite. The builder uses
`pip wheel --no-deps --no-build-isolation --no-index` and a separate local
source clone, followed by the standard
[wheel tag command](https://wheel.readthedocs.io/en/stable/reference/wheel_tags.html).
The source checkout/index is unchanged, and no credentials or Condor jobs
are involved in building or installing the package.

### 3. Review the example configuration and input provenance

Start from the complete `scratch/example.ini`, not just the excerpts below.
The example retains the historical regression interval and zero-lag H1/L1
settings:

```ini
[general]
t0 = 1433698193
tf = 1433721163

[data_quality]
science_segment = DMT-ANALYSIS_READY
veto_definer = inputs/example_vdf.xml

[pygwb_pipe]
notch_list_path = inputs/notch.txt
time_shift = H1:0,L1:0
```

There is **no `custom_job_file`**. During full workflow generation, pygwb queries
science flags and vetoes for `t0` to `tf` and derives the job list. The historical
selection produced five pipe segments; fresh database records may change, so
five is not an unconditional guarantee.

Review `accounting_group`, channels, frame types, time interval, and all analysis
settings before using the example for a different search. The accounting group
must be one you are authorized to use.

For a custom INI, add `--config /absolute/path/to/your_config.ini` to the workflow
commands below. Relative VDF/notch paths are interpreted relative to that INI's
directory, **not** the shell's working directory or the scratch root. Copy its
associated inputs too, or point it to valid absolute input paths. The helper
then copies those files into the new scratch work directory and writes absolute
paths into the effective runtime configuration. Arbitrary shell-style
`${ENV_VAR}` expansion inside the INI is not provided.

#### Input sources

The bundled notch list and VDF are the scratch test inputs. Their repositories,
pinned commits, dates, file paths, and SHA256 values are recorded once in
[Scratch input provenance](#scratch-input-provenance). Those historical
source paths are not runtime dependencies for other users.

### 4. Select the CIT pool in the INI

The shared-scratch recipe uses:

```ini
[condor]
+POOLS = "CIT"
should_transfer_files = YES
transfer_executable = True
when_to_transfer_output = ON_EXIT
transfer_output_files = ""
```

In the scratch workflow, `[condor]` options are passed to the processing jobs' submit
files; sections such as `[condor-pygwb_stats]` add job-type-specific options.
Changing an INI requires regenerating submit files and does not alter jobs
already in the queue.

CIT access points may offer CIT and IGWN resources, but this particular scratch
launcher intentionally accepts only CIT. Do not broaden it to `IGWN,CIT` without
first removing unverified shared-path assumptions. A glidein site label such as
`LIGO-CIT` is not equivalent to selecting the local CIT pool. See the
[official pool-selection guide](https://computing.docs.ligo.org/guide/htcondor/access/).

Only small shell wrappers are transferred in this recipe. The Python environment,
pygwb source, analysis inputs, and outputs still depend on shared scratch.
`should_transfer_files=YES` does not make an arbitrary absolute path visible.
The empty output-transfer list is appropriate here only because analysis outputs
are written directly to shared scratch; do not copy it to a worker-local-output
or container recipe that needs explicit output return transfers.

The example starts stats jobs at 2048 MB instead of the older 512 MB and retains
automatic memory scaling. Old host-specific exclusions are not copied into this
tutorial without a current justification.

### 5. Arrange SciToken authorization on the login host

Fresh science-flag and veto queries need a usable bearer SciToken on the login
node. For the walkthrough's lower-level workflow helper, select a private-home
bearer path in the calling shell and run the token step:

```bash
unset BEARER_TOKEN
export BEARER_TOKEN_FILE="$HOME/.cache/igwn-auth/bt_u$(id -u)"
bash "$TUTORIAL_DIR/test_run_workflow.sh" --token-only
```

Complete any browser login while the terminal waits, and continue after
`Token step completed`. The exported path above is inherited by the command
in Section 6; the launcher's own exports do not change its parent shell.

The [scratch SciToken reference](scratch/SCITOKENS.md) explains normal login,
`--reuse-token`, browser timeout/retry, custom private caches, optional
Kerberos-only use, and shell/node scope. It is the detailed authentication
reference for this method. Tokens, Vault caches, and keytabs stay outside
workflow inputs and Git.

The flag-query step, Condor CredD submission authentication, and execute-node
frame/data access are separate checks. For the container method, use the
[container Condor fix guidance](#container-condor-fix).

### 6. Prepare paths, then generate the complete workflow

The INI contains `data_quality.veto_definer` and
`pygwb_pipe.notch_list_path`. Relative values are resolved against that
INI's directory. Before any DQ download, the helper copies both files,
preserves `config.original.ini`, and writes the effective `config.ini`
with staged absolute paths. Generation then queries flags/vetoes and writes
the DAG/submit files. The DAG is named `pygwb_dagman.submit` in this
workflow, despite its `.submit` suffix.

An optional offline preparation checks the paths and stages inputs/wrappers
without downloading flags or generating DAG/submit files:

```bash
bash "$TUTORIAL_DIR/run_workflow.sh" \
    --scratch-root "$SCRATCH_ROOT" \
    --env-prefix "$ENV_PREFIX" \
    --config "$CONFIG_FILE" \
    --work-dir "$SCRATCH_ROOT/isotropic_prepare_001" \
    --prepare-only
```

Do not reuse that prepared directory for the next command. Each attempt needs a
new, nonexistent work directory; the helper deliberately refuses to overwrite
or silently resume an existing run.

To query fresh flags/vetoes and generate the complete workflow:

```bash
bash "$TUTORIAL_DIR/run_workflow.sh" \
    --scratch-root "$SCRATCH_ROOT" \
    --env-prefix "$ENV_PREFIX" \
    --config "$CONFIG_FILE" \
    --work-dir "$WORK_DIR"
```

Omitting `--prepare-only` runs `pygwb_create_isotropic_workflow`, but the helper
passes neither `--submit` nor `--run_locally`. It does not submit the DAG or run
the analysis. All four CLI wrappers use the selected environment's interpreter
and the resolved scratch source. An editable install still pointing to home is
rejected. The underlying generator's interface is documented in the
[pygwb workflow guide](https://pygwb.docs.ligo.org/pygwb/workflow.html).

After successful generation, the layout is:

```text
<WORK_DIR>/
├── inputs/                   # copied VDF and notch list
├── runtime/                  # four transferred CLI wrappers
├── cache/                    # generation-time caches
├── config.original.ini       # exact original INI snapshot
├── config.ini                # rendered absolute-path configuration
├── preparation.json          # selected paths and input checksums
├── generation.log
└── workflow/
    ├── config.ini
    ├── condor/               # processing submit files and DAG
    ├── output/segment_lists/jobfile.dat
    └── output/               # analysis products appear after execution
```

Check `generation.log` ends successfully, the job list covers the intended
selection, and every DAG-referenced submit file exists. For example:

```bash
tail -n 30 "$WORK_DIR/generation.log"
wc -l "$WORK_DIR/workflow/output/segment_lists/jobfile.dat"
find "$WORK_DIR/workflow/condor" -maxdepth 1 -name '*.submit' -type f
```

Inspect the effective executable, input paths, resource requests, and pool in
those files before submission. Pipe-job count is not total DAG node count:
combine, stats, and HTML are additional stages. Inspect actual submit files;
`preparation.json` describes preparation and is not a live submission/status log.

### 7. Submit manually, only when ready

The following command **does submit jobs**. Run it only after checking the
configuration, paths, job list, accounting group, and intended resource use:

```bash
cd "$WORK_DIR/workflow/condor"
condor_submit_dag pygwb_dagman.submit
```

Record the returned DAGMan cluster ID. Do not submit the same workflow twice.
For command semantics, see the
[HTCondor DAG submission manual](https://htcondor.readthedocs.io/en/lts/man-pages/condor_submit_dag.html).

Use `condor_q` with your returned cluster ID to inspect the queue. Avoid tight
polling; the original validation used at least 20 minutes between queue queries.
Local DAGMan/event logs can be inspected without repeatedly querying the schedd:

```bash
tail -n 40 "$WORK_DIR/workflow/condor/pygwb_dagman.submit.dagman.out"
```

Do not infer success only because jobs have disappeared from the queue. Confirm
DAGMan finished with status zero, required jobs terminated successfully, and the
expected combined products, stats plots, and HTML page were produced. Check the
products with the same environment and your analysis validation procedure before
using them scientifically. Review retries and Hold events even if the DAG later
completes successfully. Queue usage is described in the
[HTCondor query manual](https://htcondor.readthedocs.io/en/lts/man-pages/condor_q.html).

#### Copy a completed run to home

After confirming successful DAG completion and checking the expected products,
choose a new destination on the same LIGO server:

```bash
ARCHIVE_DIR="$HOME/isotropic_results/$(basename "$WORK_DIR")"
mkdir -p "$(dirname "$ARCHIVE_DIR")"
test ! -e "$ARCHIVE_DIR" && test ! -L "$ARCHIVE_DIR" && cp -a -- "$WORK_DIR" "$ARCHIVE_DIR"
```

The existence check prevents merging into an earlier copy. This copies the
run directory, including configs, staged inputs, logs, and generated products.
It does not copy the separate Conda prefix or private token cache, and does
not move data off the server. Result copying is manual.

### 8. Common failure modes

| Symptom | What to check |
| --- | --- |
| Missing builder/lock or unknown source ref | Include the builder and package locks in the checkout, and select a local commit/tag. Select a valid build manifest for reuse, or use the optional build route. An explicitly supplied wheel must have the matching SHA256. |
| Flag/veto HTTP 401 or 403 | Check your own token discovery, expiry, audience/scope, and site setup. Do not print token contents or assume the Python version is the cause. |
| `table keycache already exists` | The helper serially initializes the public-key cache before H1/L1 queries. Preserve the log if it still fails and retry into a new work directory after diagnosing that cache; this initialization does not renew a bearer token. |
| `CRED: startCommand to CredD failed` | Diagnose submission-host credential/delegation setup separately from segment-query authorization. A temporary Kerberos TGT resolved the historical case; it is not a universal diagnosis or reason to store permanent credentials. |
| Executable/source path missing on a worker | Verify the actual pool, mount visibility, rendered paths, and scratch source location. Home visibility on the login host is not evidence of worker visibility. |
| Jobs remain idle after disabling file transfer | A FileSystemDomain equality requirement can exclude all candidates. Inspect the effective requirements; changing transfer policy still does not establish scratch visibility. |
| Memory Hold, especially stats | Check effective memory requests and event logs. The example raises the initial stats allocation and retains automatic scaling; other resource needs still depend on the workload. |
| Nonfatal Python 3.12 escape warning | A known warning exists in the older workflow code. Distinguish warnings from exceptions; do not alter an otherwise pinned environment solely on that warning. |

CIT home mounting is being removed progressively. Neither `$HOME` nor an
`EPNFS=true` advertisement proves that a particular path is visible in a job.
Background: [worker home-mount roadmap](https://computing.docs.ligo.org/guide/compsoft/roadmap/LIGOLab/remove_nfs_homedir/).

### 9. Scripts and quick test commands

| Script | Purpose |
| --- | --- |
| `quick_start.sh` | Combined Python 3.11 example: create environment, handle token authorization, and generate workflow files |
| `build_pygwb_wheel.sh` | User entry point for independent wheel builds; invokes the Python helper |
| `build_pygwb_wheel.py` | Internal build/manifest helper invoked by the shell scripts |
| `create_condor_env.sh` | Create locked environments and install from a wheel manifest, explicit wheel/hash, or an automatic build |
| `check_environment.py` | Optional imports/backend/CLI checks |
| `run_workflow.sh` | Select the environment interpreter and forward workflow options |
| `prepare_workflow.py` | Stage scratch inputs/wrappers and optionally generate the workflow |
| `test_create_condor_env.sh` | Short scratch initialization launcher; reuse a wheel manifest or build/install automatically |
| `test_run_workflow.sh` | Select an existing environment by prefix, handle token modes, and generate a workflow |

#### Quick test launchers

For all options and path overrides, see the [scratch shell command reference](scratch/README.md).

For the independent-wheel route, add `--wheel-manifest /path/to/manifest.json`
to the creation launcher. The commands below retain the optional combined
build-and-install shortcut.

From the repository root, this example creates a Python 3.12 environment and
passes its path explicitly to the workflow launcher:

```bash
cd tutorials/isotropic_workflow/scratch
ENV_PREFIX="/scratch/$(id -un)/pygwb_posto4_test/conda/envs/condor_fix_test_py312"
./test_create_condor_env.sh 3.12 --show-config
./test_run_workflow.sh --env-prefix "$ENV_PREFIX" --show-config
./test_create_condor_env.sh 3.12
./test_run_workflow.sh --token-only
# Complete any browser login and wait for "Token step completed".
./test_run_workflow.sh --env-prefix "$ENV_PREFIX" --reuse-token
```

Skip environment creation when the selected prefix already exists. The
installer refuses existing prefixes; generation always uses a new work
directory. The creation launcher also accepts `3.11`. The workflow
launcher always selects its environment by path and is independent of those
creation settings. `--help` and `--show-config` perform no
installation, wheel building, authentication, or generation.

These test-launcher defaults differ from the custom-prefix walkthrough in
Sections 1-6. The values can be selected through environment variables:

| Setting | Default / override |
| --- | --- |
| Scratch root | `/scratch/$(id -un)`; `SCRATCH_ROOT` |
| Conda root | Creation only: `$SCRATCH_ROOT/pygwb_posto4_test/conda`; `TEST_CONDA_ROOT` |
| Environment name | Creation only: `condor_fix_test_py311` or `condor_fix_test_py312`; `TEST_ENV_NAME` |
| Environment prefix | Workflow requires `--env-prefix PREFIX` or `TEST_ENV_PREFIX`; no inferred default |
| Work directory | New `$SCRATCH_ROOT/pygwb_posto4_test/runs/<environment-directory-name>-<UTC>-<PID>`; `TEST_WORK_DIR` |
| INI | `example.ini` beside the scripts; workflow-only `TEST_CONFIG_FILE` |

For a custom creation setup, select a root/name and pass the resulting
prefix explicitly to the workflow launcher:

```bash
export SCRATCH_ROOT="/scratch/$(id -un)"
export TEST_CONDA_ROOT="$SCRATCH_ROOT/my_isotropic_test/conda"
export TEST_ENV_NAME="my_isotropic_py312"
ENV_PREFIX="$TEST_CONDA_ROOT/envs/$TEST_ENV_NAME"
./test_create_condor_env.sh 3.12 --show-config
./test_run_workflow.sh --env-prefix "$ENV_PREFIX" --show-config
```

Only the `test_*.sh` launchers read these environment overrides; the lower-level
helpers use the CLI options demonstrated in the walkthrough.
`test_run_workflow.sh --env-prefix PREFIX --prepare-only` is offline and cannot be combined with
token options. See [SCITOKENS.md](scratch/SCITOKENS.md) for authentication-mode
details. None of the scripts submits Condor jobs; Section 7 contains the
separate manual submission command.

### 10. Scratch validation history

- **2026-10-22:** the Python 3.11 and 3.12 scratch deployments completed the
  full CIT pipeline.
- **2026-10-27:** offline packaging checks covered 418 pinned Conda records for
  Python 3.11 and 422 for Python 3.12. They also covered shell/Python syntax, input parsing and hashes, wrapper paths,
  default/custom roots, and submit descriptions. Existing directories and
  accidental `--submit` arguments were refused.
- **2026-11-03:** the user-created Python 3.12 test environment completed fresh
  flag/veto downloads and generation, producing five pipe segments and ten DAG
  nodes. This record covers generation, not execution of that new DAG.
- **2026-11-11:** the generic test launchers passed 12 offline authentication
  and cache regression checks. Public-key cache initialization also passed
  with both supported Python versions. Those checks used a fake authentication
  client and nonsecret fixtures.

- **2026-11-11, wheel builds:** Python 3.11 and 3.12 built source commit
  `ceb0c726e1ca45d3bb89dd82d520ef6c6d4cafa9`, producing project version
  `1.5.2.dev20` with `cp311` and `cp312` and
  `none-linux_x86_64` tags. Internal tags, filenames, and RECORD hashes
  matched. Each wheel installed into a separate target using its matching
  interpreter.
- **2026-11-11, automatic initialization:** eleven offline helper tests covered
  environment creation, wheel building and installation, one source commit for
  `all`, artifact/hash checks, source-ref errors, option forwarding, and
  preservation of existing output directories. Conda and installation calls
  were mocked for these flow tests; no fresh full Conda environment was
  created and no existing runtime environment was updated.

- **2026-11-13, independent batch/reuse:** Python 3.11 and 3.12 built
  commit `de491d60432c3ecca7f6c3b92aedab24f5b8f6bc` in one batch, producing
  `1.5.2.dev22` artifacts with matching `cp311` and `cp312`
  tags. Each wheel installed and imported from a separate target using its
  matching interpreter. Eighteen offline helper tests covered automatic
  builds, single/batch manifest reuse, hash/Python mismatch rejection before
  Conda creation, and existing-directory preservation. Conda/install calls
  were mocked in those helper tests.
- **2026-11-13, staging/authentication:** an offline preparation fixture
  preserved the original INI and staged the effective INI/VDF/notch before
  generation. Normal authentication and reuse-only checks passed with a fake
  client. This update created no fresh full Conda environment and performed
  no real authentication, DQ query, Condor submission, or result copying.

These results describe the scratch Condor fix. They do not establish a
container execution result or a clean-clone installation result for every
supported version.

## Container Condor fix

For a portable container/file-transfer deployment, follow the tutorial linked
in the [container README](container/README.md). GitLab access may require an authenticated IGWN
session.

The `container/` directory is reserved for that method. It currently contains
only that tutorial link; no image, build recipe, or container execution test is
included here. The scratch environment locks, CIT selection, shared paths, and
empty output-transfer list are specific to the scratch layout. Use the
container tutorial for its runtime and file-transfer configuration.

## Scratch input provenance

These files reproduce the input definitions used for the October 2026 local
scratch workflow regression. They are not synthetic empty placeholders and
must not be treated as generally approved inputs for every observation run.

Only provenance comments were added. The original data rows and XML tree are
unchanged. The comments change the file checksums, so both hashes are recorded.
No raw strain data, posterior results, credentials, or job results are bundled.

Bundled UTC: 2026-10-27T06:54:47.132898+00:00
Source references updated: 2026-11-11. Dates below use UTC.

### `example_vdf.xml`

- Original filename: `H1L1V1-HOFT_C01_O4_STOCH.xml`.
- Upstream repository: `detchar/veto-definitions` on git.ligo.org.
- Selected baseline: [commit `f210a395c1b3a67d077d1fc758d859f5b9fba51a`](https://git.ligo.org/detchar/veto-definitions/-/commit/f210a395c1b3a67d077d1fc758d859f5b9fba51a), **2026-05-01**.
- Path at that commit: `stoch/O4/H1L1V1-HOFT_C01_O4_STOCH.xml`.
- Local Git checkout: `/home/mai.qiao/code/ligo/vdf/veto-definitions`.
- Commit timestamp: `2026-05-01T19:13:34+00:00`.
- Local source/archive owner: `mai.qiao`. This describes the local copy, not authorship.
- Archived source: `/home/mai.qiao/public_html/postO4/test_condor_fix/vdf/H1L1V1-HOFT_C01_O4_STOCH.xml`.
- Tested scratch snapshot: `/scratch/mai.qiao/condor_fix_retest_20261021_mount_assumed/inputs/H1L1V1-HOFT_C01_O4_STOCH.xml`.
- Original / commit-file SHA256: `1944d953a0a0f8e5038565860d8c33bc55d18e9735ca11105d52df7d458ca283`.
- Bundled SHA256: `ec68eaa51659213c6e9d72b68a6ea810f74fcfb0818de958a286a4bc62a58275`.
- Bundled SHA256 before the 2026-11-11 source-comment update: `78dbe7375182f1df7e8d65c89186effb7a9eaba7cd0ba0b9269b27353bc7dc8d`.

### `notch.txt`

- Original filename: `notchlist_HL_O4b_prelim.txt`.
- Upstream repository: `stochastic/stochasticdetchar` on git.ligo.org.
- Starting-point baseline: [commit `07e898807dad3f1c42216b60a97f7d81d9b9577d`](https://git.ligo.org/stochastic/stochasticdetchar/-/commit/07e898807dad3f1c42216b60a97f7d81d9b9577d), **2025-11-28**.
- Path at that commit: `O4/notchlists/HL/notchlist_HL_O4b_prelim.txt`.
- Local Git checkout: `/home/mai.qiao/code/ligo/notchlist/stochasticdetchar`.
- Commit timestamp: `2025-11-28T06:18:34+00:00` (2025-11-27 22:18:34 at UTC-08:00).
- Local source/archive owner: `mai.qiao`. This describes the local copy, not authorship.
- Archived source: `/home/mai.qiao/public_html/O4_isotropic_run/O4c2/test_run/notchlist/test_run/notchlist_HL_O4b_prelim.txt`.
- Tested scratch snapshot: `/scratch/mai.qiao/condor_fix_retest_20261021_mount_assumed/inputs/notchlist_HL_O4b_prelim.txt`.
- Original / commit-file SHA256: `02b7bd3ac8cc1640a44a3b80720b22b8934ff3ab310a978973860cb82f7ab60f`.
- Bundled SHA256: `2c470ac40bae259b536b0168f4214a2e4e407153387db02b2df592a27e3a0322`.
- Bundled SHA256 before the 2026-11-11 source-comment update: `ee3fcb3fa81829f5265b3a3b7e9473632d2f1c4fad35298d0d56a52458a62101`.

### Scope and upstream attribution

After removing the added provenance comments, both bundled files are
byte-for-byte identical to their paths at the commits listed above. The
original hashes also match those Git objects. The comparison used the two
local Git checkouts; no access to the GitLab web interface was needed.

The notch list is the 2025-11-28 O4b preliminary starting point reused for
this O4c2 test. The VDF is the selected 2026-05-01 revision, described as the
latest available selection for this setup. These examples pin those commits
rather than following upstream HEAD automatically.

Only provenance comments changed on 2026-11-11. Notch rows and the VDF payload
remain the archived test inputs. The current bundled hashes include the
source-reference comments; the pre-update hashes describe the copies used
for the October/November test history.

The example INI preserves the tested interval t0=1433698193, tf=1433721163,
H1/L1 zero lag, and the original analysis parameters. The definitions have not
been independently re-approved here for formal analyses of that or any other
interval. Review run/calibration applicability with the data-quality owners
before scientific use. Fresh remote science/veto records may change over time.

The notch parser expects comma-separated minimum-frequency, maximum-frequency,
and description fields. Lines beginning with `#` are comments. The VDF must be
parsed as a LIGO-LW veto-definer document, not as arbitrary XML.

These are local server-side copies. This provenance record does not grant a
new license or permission to publish restricted material. No repository push or
transfer outside the current LIGO system was performed.
