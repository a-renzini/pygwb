# Scratch Condor fix: SciToken authentication

This note belongs to the [scratch Condor fix](../README.md#scratch-condor-fix).
It describes [test_run_workflow.sh](test_run_workflow.sh) and how its token
selection reaches the workflow generator for login-node science-flag and veto
downloads. For the other deployment method, use the
[container Condor fix guidance](../README.md#container-condor-fix).

## What “activate a SciToken” means here

There is no separate SciToken activation command or shell environment to source.
The launcher selects a bearer-token file and exports its **path**:

```bash
unset BEARER_TOKEN
export BEARER_TOKEN_FILE="$token_file"
```

`unset BEARER_TOKEN` removes a potentially stale inline bearer inherited from
another shell. `BEARER_TOKEN_FILE` tells the downstream authentication code
where to discover the bearer token. Exporting this path does not acquire a
token, renew it, or establish that a service will accept it.

Normal mode additionally runs `htgettoken` to obtain/reuse authorization and
write the selected file before generation. `--reuse-token` skips that client
call and uses the existing file. The later flag/veto request is the service-side
test of whether the bearer is accepted.

Conda activation is a separate matter. These workflow helpers select the
environment's Python by its explicit prefix; `conda activate` neither acquires
nor selects the SciToken used by the launcher. Authentication uses the
`htgettoken` available on the invoking login shell's `PATH`.

## Authorization choices independent of wheel/environment setup

SciToken acquisition and file selection are independent of building wheels
and creating Conda environments. Run the token step near workflow generation
so that a long build does not consume the authorization lifetime.
For generation examples, select an existing environment by its actual path:

```bash
ENV_PREFIX="/scratch/$(id -un)/path/to/existing-conda-env"
```

| Goal | Command from the scratch directory |
| --- | --- |
| Obtain authorization when needed, or let the client reuse its valid cache | `./test_run_workflow.sh --token-only` |
| Select/check an existing private bearer without invoking htgettoken | `./test_run_workflow.sh --token-only --reuse-token` |
| Use the selected existing file for flag downloads and generation | `./test_run_workflow.sh --env-prefix "$ENV_PREFIX" --reuse-token` |

For a custom existing file, export its private-home path with
`BEARER_TOKEN_FILE` before those commands. The reuse-only token step checks
the file, not the service-side authorization. Normal mode may reuse cached
authorization rather than force a new login. A keytab remains optional.

## Recommended use

Run these commands from this tutorial's `scratch/` directory, in your own
interactive login-node terminal. Create the selected scratch environment first
if needed; the token-only step itself does not require it.

```bash
./test_run_workflow.sh --token-only
```

If the client shows a browser/device-login URL, open the **new URL** in a browser
on your own computer, finish the institution login/MFA, and keep the terminal
waiting. `No web open command defined` is expected when the remote shell cannot
open a browser automatically. The htgettoken 2.6 implementation inspected on the
test host stops polling after about two minutes; on timeout, rerun this command
and use its new URL. Never paste the device URL or one-time code into a report.

After the terminal reports `Token step completed`, run:

```bash
./test_run_workflow.sh --env-prefix "$ENV_PREFIX" --reuse-token
```

The second invocation chooses the same default private-home file, downloads
fresh science flags/vetoes, and generates the job list and DAG/submit files.
It does not submit Condor jobs. `--env-prefix` selects the interpreter and
installed pygwb directly; no Python version or creation-launcher defaults
are used to derive the environment.

For a single invocation that performs normal authentication and then generates
the workflow, omit `--reuse-token`:

```bash
./test_run_workflow.sh --env-prefix "$ENV_PREFIX"
```

The November 3 Python 3.12 user-run test completed interactive authorization and
fresh generation with five job-list rows and ten DAG nodes. This was generation
validation; it did not establish execution of that new DAG.

## Step 1: select private credential paths

The script computes these paths from the current user and optional overrides:

```bash
auth_cache=$(realpath -m -- "${TEST_AUTH_CACHE_DIR:-$HOME/.cache/igwn-auth}")
uid=$(id -u)
token_file=$(realpath -m -- "${BEARER_TOKEN_FILE:-$auth_cache/bt_u$uid}")
vault_file=$(realpath -m -- "$auth_cache/vt_u$uid")
```

The actual launcher additionally resolves home and checks that these credential
paths remain below it. No username or UID is hard-coded. With no overrides:

| Path | Purpose |
| --- | --- |
| `$HOME/.cache/igwn-auth/bt_u<UID>` | Bearer SciToken used by flag/veto requests |
| `$HOME/.cache/igwn-auth/vt_u<UID>` | Vault authorization cache used by htgettoken |
| `$HOME/.cache/igwn-auth/tmp/` | Private temporary directory for htgettoken |

The cache directory is created with mode `700`; new credential files are
private and are set to `600` after successful acquisition. Existing files are
checked for the current owner, readability, nonzero size, and absence of
group/other permissions. The launcher does not decode their contents.

A bare `htgettoken -a vault.ligo.org -i igwn` command can select a different,
node-local default cache. Its success does not mean this launcher's explicit
home cache has been populated. Use the token-only step for this cache, or set
`BEARER_TOKEN_FILE` to your own existing private-home bearer file. Do not copy
credentials into the repository, workflow inputs, or shared scratch.

## Step 2: authenticate or reuse

In normal mode, after preparing private directories and setting `umask 077`,
the effective client invocation is:

```bash
TMPDIR="$auth_cache/tmp" htgettoken \
    -a vault.ligo.org \
    -i igwn \
    --minsecs=3600 \
    --vaulttokenfile="$vault_file" \
    --outfile="$token_file"
```

The variables above are the launcher's selected paths, not literal placeholders
to paste into an unprepared shell. htgettoken may reuse cached authorization or
attempt its normal Kerberos/SSH/browser mechanisms as available. Normal mode
does not require a keytab and does not add `--nooidc --nossh`. If the client
returns an error, the launcher exits before any flag query or workflow creation.

`--minsecs=3600` is a cached-bearer reuse threshold. It does not request a
one-hour login, extend token expiry, or guarantee that every service request
will remain authorized for that period. Bearer and Vault cache lifetimes are
separate. The launcher configures no background renewal or longer-lived token.

With `--reuse-token`, the client invocation is skipped. Only file checks are
performed before generation; audience, scope, and expiry are not validated by
those checks. A file can exist and still fail the service request with 401/403.

| Option | Authentication action | What follows |
| --- | --- | --- |
| No token option | Normal htgettoken flow | Full workflow generation |
| `--refresh-token` / `--interactive-token` | Aliases for normal flow; caches may still be reused | Full workflow generation |
| `--reuse-token` | Existing bearer file only | Full workflow generation |
| `--token-only` | Selected token mode, normal by default | Exit after file checks; no flag query |
| `--keytab-token` | Explicit Kerberos-only flow | Full generation, or exit with `--token-only` |
| `--show-config` | None | Display paths only |
| `--prepare-only` | None | Offline input/wrapper preparation; incompatible with token options |

Only explicit `--keytab-token` mode adds `--nooidc --nossh`. Its keytab selection
order is `KRB5_CLIENT_KTNAME`, `KRB5_KTNAME`, then
`$HOME/.kerberos/ligo.org.keytab`; it sets both keytab variables for the client.
A keytab is a Kerberos credential, not the bearer file, and is optional for
normal interactive use. The launcher does not create or modify keytabs.

## Step 3: pass the file path to the generator

The inherited process environment carries `BEARER_TOKEN_FILE` along this chain:

```text
test_run_workflow.sh
  -> /bin/bash run_workflow.sh
    -> <selected-prefix>/bin/python prepare_workflow.py
      -> <selected-prefix>/bin/python pygwb_create_isotropic_workflow
        -> token-aware authentication for science-flag/veto queries
```

[prepare_workflow.py](prepare_workflow.py) copies `os.environ` for the generator,
then overrides its executable path and run-local cache locations. It preserves
`BEARER_TOKEN_FILE`. The generator and its authentication dependencies can
therefore discover the selected file. The launcher does not construct an HTTP
Authorization header itself or pass token contents on the command line.

The run-local SciTokens public signing-key SQLite cache is initialized serially
before concurrent H1/L1 queries. That initialization does not load a bearer or
contact a service; it avoids a separate cold-cache directory/table race. It
does not authenticate the user or repair a 401/403 response.

## Step 4: understand shell and node scope

The export above affects the script and its children. Running a script as
`./test_run_workflow.sh` does not export variables back into its parent shell.
In particular, a successful `--token-only` call creates/checks the file but does
not alter the calling shell's environment. A later test-launcher invocation
selects the same path independently.

For direct use of the lower-level `run_workflow.sh` helper in another shell,
export the file path explicitly there:

```bash
unset BEARER_TOKEN
export BEARER_TOKEN_FILE="$HOME/.cache/igwn-auth/bt_u$(id -u)"
# Then invoke run_workflow.sh with your selected prefix and a new work directory.
```

If you chose a different private-home cache, export that actual bearer path
instead. You do not need to source the test launcher or modify `.bashrc`.
Another shell or login node can reuse the file only if it can read the same
home cache and the token is still accepted. A shared filename does not extend
expiry or guarantee cross-node authorization.

Flag authorization is needed on the login node during generation. Once the
flag-derived job list exists, that query phase is complete. Condor CredD
submission authentication and execute-node frame/data access are separate
checks. The bearer, Vault cache, and keytab are not transferred with the job.

## Check the selection without exposing credentials

```bash
./test_run_workflow.sh --show-config
```

This displays the selected bearer path without authentication, reading token
contents, or creating workflow files. File metadata can help diagnose discovery
or permissions, but cannot prove validity or audience/scope. Do not use `cat`,
token decoding, or shell tracing to collect credential contents for reports.

| Failure | Next step |
| --- | --- |
| Browser approval times out | Rerun `--token-only`, use the new URL, and finish login while the terminal waits |
| Kerberos fails and OIDC begins | Follow browser instructions in normal mode; diagnose Kerberos separately for explicit keytab-only use |
| Flag/veto request returns 401/403 | Review bearer selection and authorization; reauthorize if needed and use a new workflow directory |
| Vault reports sealed/unavailable | Preserve the failure; avoid automatic repeated login attempts |
| `CRED: startCommand to CredD failed` | Diagnose Condor submission credentials separately from flag authorization |

Keep failed workflow directories and `generation.log`. Useful reports contain
the operation, nonsecret error category, and relevant file paths; exclude token
contents, device-login URLs, one-time codes, and full authentication debug dumps.

References: [htgettoken client options](https://github.com/fermitools/htgettoken/blob/master/htgettoken.html),
[MIT Kerberos environment variables](https://web.mit.edu/kerberos/krb5-latest/doc/user/user_config/kerberos.html),
and [the scratch walkthrough](../README.md#5-arrange-scitoken-authorization-on-the-login-host).
