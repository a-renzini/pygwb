#!/usr/bin/env python3
"""Stage a fresh CIT scratch workflow; never submit jobs or mint credentials."""
import argparse
import configparser
import hashlib
import importlib.util
import json
import os
import pwd
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

COMMANDS = ("pygwb_pipe", "pygwb_combine", "pygwb_stats", "pygwb_html")
HERE = Path(__file__).resolve().parent


# Initialize only the public signing-key cache before GWPy starts concurrent
# H1/L1 queries. No token is loaded and no network request is made here.
INIT_SCITOKENS_CACHE = r"""
import os
from pathlib import Path
import sqlite3
from scitokens.utils import config
from scitokens.utils.keycache import KeyCache
root = Path(os.environ['XDG_CACHE_HOME']).resolve()
override = config.get('cache_location')
if override and Path(override).expanduser().resolve() != root:
    raise RuntimeError('SciTokens cache_location overrides the run-local cache; review that configuration first.')
(root / 'scitokens').mkdir(parents=True, exist_ok=True)
cache = KeyCache()
if cache.cache_location is None:
    raise RuntimeError('SciTokens public-key cache could not be initialized.')
location = Path(cache.cache_location).resolve()
if root not in location.parents:
    raise RuntimeError('SciTokens cache escaped the selected run directory.')
with sqlite3.connect(str(location)) as connection:
    if not connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='keycache'").fetchone():
        raise RuntimeError('SciTokens public-key cache table is missing.')
print('SciTokens public-key cache initialized serially; no credentials loaded or network requests made.')
"""


def on_scratch(path):
    return Path('/scratch') in path.parents


def default_scratch_root():
    """Use the current CIT Unix account, not a bundled author's username."""
    return Path('/scratch') / pwd.getpwuid(os.geteuid()).pw_name


def resolve_scratch_path(path, scratch_root):
    """Resolve relative runtime paths below the selected scratch root."""
    path = path.expanduser()
    if not path.is_absolute():
        path = scratch_root / path
    return path.resolve()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_wrapper(prefix, source, command):
    lines = [
        '#!/bin/bash', 'set -euo pipefail',
        'env_prefix=' + shlex.quote(str(prefix)),
        'source_root=' + shlex.quote(str(source)),
        'job_dir="${_CONDOR_SCRATCH_DIR:-$PWD}"',
        'export PATH="$env_prefix/bin:/usr/bin:/bin"',
        'export CONDA_PREFIX="$env_prefix"',
        'export PYTHONPATH="$source_root"',
        'export PYTHONDONTWRITEBYTECODE=1',
        'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
        'mkdir -p "$job_dir/cache/matplotlib" "$job_dir/cache/xdg" "$job_dir/cache/tmp"',
        'export MPLCONFIGDIR="$job_dir/cache/matplotlib" '
        'XDG_CACHE_HOME="$job_dir/cache/xdg" TMPDIR="$job_dir/cache/tmp"',
        'export LIGO_DATAFIND_SERVER=datafind.ldas.cit:80 GWDATAFIND_SERVER=datafind.ldas.cit:80',
        'exec "$env_prefix/bin/python" -u "$env_prefix/bin/' + command + '" "$@"',
    ]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scratch-root', type=Path, default=default_scratch_root(),
                        help='Base for relative paths; default: /scratch/<current Unix username>.')
    parser.add_argument('--env-prefix', type=Path, required=True,
                        help='Absolute environment prefix, or a path relative to --scratch-root.')
    parser.add_argument('--work-dir', type=Path, required=True,
                        help='New absolute work directory, or a path relative to --scratch-root.')
    parser.add_argument('--config', type=Path, default=HERE / 'example.ini')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    scratch_root = args.scratch_root.expanduser()
    if not scratch_root.is_absolute():
        parser.error('--scratch-root must be an absolute path below /scratch.')
    scratch_root = scratch_root.resolve()
    if not on_scratch(scratch_root):
        parser.error('--scratch-root must select a user/project directory below /scratch, not /scratch itself.')
    prefix = resolve_scratch_path(args.env_prefix, scratch_root)
    work = resolve_scratch_path(args.work_dir, scratch_root)
    template = args.config.expanduser().resolve(strict=True)
    if prefix != Path(sys.prefix).resolve():
        parser.error('Run using the selected environment interpreter.')
    if not on_scratch(prefix) or not on_scratch(work):
        parser.error('This recipe requires environment and work directory below /scratch.')
    raw_work = args.work_dir.expanduser()
    if not raw_work.is_absolute():
        raw_work = scratch_root / raw_work
    if work.exists() or raw_work.is_symlink():
        parser.error('Use a new, nonexistent work directory; existing runs are not overwritten.')
    spec = importlib.util.find_spec('pygwb')
    if spec is None or spec.origin is None:
        parser.error('pygwb is not installed in the selected environment.')
    source = Path(spec.origin).resolve().parent.parent
    if not on_scratch(source):
        parser.error(
            'pygwb still resolves outside /scratch; '
            'install the pinned wheel or relocate the editable source first.'
        )
    for command in COMMANDS + ('pygwb_create_isotropic_workflow',):
        if not (prefix / 'bin' / command).is_file():
            parser.error('Missing environment CLI: ' + command)
    config = configparser.ConfigParser()
    config.read(template)
    required = ('general', 'executables', 'data_quality', 'pygwb_pipe',
                'pygwb_combine', 'pygwb_stats', 'pygwb_html', 'condor')
    if any(section not in config for section in required):
        parser.error('Template is missing a required section.')
    if 'custom_job_file' in config['data_quality']:
        parser.error('Use t0/tf and fresh science flags, not custom_job_file.')
    if config['data_quality'].get('science_segment') != 'DMT-ANALYSIS_READY':
        parser.error('This example expects DMT-ANALYSIS_READY.')
    if config['condor'].get('+pools', '').strip('"') != 'CIT':
        parser.error(
            'The shared-scratch recipe is restricted to CIT; '
            'see the container tutorial for portable deployment.'
        )
    if int(config['general']['t0']) >= int(config['general']['tf']):
        parser.error('t0 must be smaller than tf.')
    inputs = {}
    for section, key, name in (
        ('data_quality', 'veto_definer', 'example_vdf.xml'),
        ('pygwb_pipe', 'notch_list_path', 'notch.txt'),
    ):
        path = Path(config[section][key]).expanduser()
        if not path.is_absolute():
            path = template.parent / path
        path = path.resolve(strict=True)
        if not path.is_file():
            parser.error('Input is not a regular file: ' + str(path))
        inputs[(section, key)] = (path, name)
    work.mkdir(parents=True, exist_ok=False)
    (work / 'inputs').mkdir()
    (work / 'runtime').mkdir()
    shutil.copyfile(template, work / 'config.original.ini')
    for name in ('matplotlib', 'xdg', 'tmp'):
        (work / 'cache' / name).mkdir(parents=True)
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'submitted': False, 'pool': 'CIT', 'scratch_root': str(scratch_root),
        'env_prefix': str(prefix),
        'pygwb_source_root': str(source), 'template_sha256': digest(template),
        'template_copy': 'config.original.ini',
        'flag_queries_requested': not args.prepare_only, 'inputs': {},
    }
    for (section, key), (source_file, name) in inputs.items():
        target = work / 'inputs' / name
        shutil.copyfile(source_file, target)
        config[section][key] = str(target)
        manifest['inputs'][name] = {'source': str(source_file), 'sha256': digest(target)}
    for command in COMMANDS:
        wrapper = work / 'runtime' / ('run_' + command + '.sh')
        wrapper.write_text(make_wrapper(prefix, source, command))
        wrapper.chmod(0o750)
        subprocess.run(['/bin/bash', '-n', str(wrapper)], check=True)
        config['executables'][command] = str(wrapper)
    # Outputs are deliberately written to shared scratch, not returned from
    # worker-local directories. Do not copy this rule to a portable recipe.
    config['condor'].update({
        'universe': 'vanilla', 'should_transfer_files': 'YES',
        'transfer_executable': 'True', 'when_to_transfer_output': 'ON_EXIT',
        'transfer_output_files': '""', '+pools': '"CIT"',
    })
    rendered = work / 'config.ini'
    with rendered.open('w') as stream:
        config.write(stream)
    (work / 'preparation.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Prepared scratch inputs, absolute paths, and four transferred wrappers.')
    if args.prepare_only:
        print('Prepare-only: no flag download, workflow generation, or Condor submission.')
        return
    environment = os.environ.copy()
    environment.update({
        'PATH': str(prefix / 'bin') + ':/usr/bin:/bin',
        'MPLCONFIGDIR': str(work / 'cache/matplotlib'),
        'XDG_CACHE_HOME': str(work / 'cache/xdg'),
        'TMPDIR': str(work / 'cache/tmp'), 'PYTHONDONTWRITEBYTECODE': '1',
    })
    # Any bearer token must already be available in the caller's environment.
    # Do not print, copy, create, or refresh it here.
    with (work / 'generation.log').open('w') as log:
        subprocess.run([str(prefix / 'bin/python'), '-B', '-c', INIT_SCITOKENS_CACHE],
                       env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([
            str(prefix / 'bin/python'), '-B', str(prefix / 'bin/pygwb_create_isotropic_workflow'),
            '--verbose', '--basedir', str(work / 'workflow'), '--configfile', str(rendered),
        ], env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    print('Workflow generated without --submit; see workflow/condor and generation.log.')


if __name__ == '__main__':
    main()
