#!/usr/bin/env python3
"""Build a pygwb wheel with a selected Python, without changing runtime environments."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from email.parser import BytesParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIRED_TOOLS = ("pip", "setuptools", "setuptools-scm", "wheel")
PYTHON_INFO = """
import importlib.metadata
import json
import sys
import sysconfig
tools = {}
for name in ("pip", "setuptools", "setuptools-scm", "wheel"):
    try:
        tools[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        tools[name] = None
print(json.dumps({
    "version": ".".join(map(str, sys.version_info[:3])),
    "major_minor": ".".join(map(str, sys.version_info[:2])),
    "executable": sys.executable,
    "implementation": sys.implementation.name,
    "platform_tag": sysconfig.get_platform().replace("-", "_").replace(".", "_"),
    "tools": tools,
}))
"""


def git(source, *args):
    return subprocess.check_output(
        ["git", "-C", str(source)] + list(args),
        universal_newlines=True, stderr=subprocess.PIPE,
    ).strip()


def choose_python(version, requested):
    candidates = [requested] if requested else ["python" + version, sys.executable, "python3", "python"]
    for candidate in dict.fromkeys(candidates):
        executable = shutil.which(candidate)
        if executable is None:
            continue
        result = subprocess.run(
            [executable, "-I", "-B", "-c", PYTHON_INFO],
            universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if result.returncode:
            if requested:
                raise ValueError("Cannot inspect --python: " + result.stderr.strip())
            continue
        info = json.loads(result.stdout)
        if info["major_minor"] == version:
            if info["implementation"] != "cpython" or info["platform_tag"] != "linux_x86_64":
                raise ValueError("These scratch wheels require CPython on Linux x86_64.")
            return info
        if requested:
            raise ValueError(
                "--python is Python " + info["major_minor"] + "; expected " + version
            )
    raise ValueError("Python " + version + " was not found; pass --python /path/to/python.")


def inspect_wheel(path, snapshot, expected_tag):
    with zipfile.ZipFile(str(path)) as archive:
        names = archive.namelist()
        metadata_files = [name for name in names if name.endswith(".dist-info/METADATA")]
        wheel_files = [name for name in names if name.endswith(".dist-info/WHEEL")]
        if len(metadata_files) != 1 or len(wheel_files) != 1:
            raise ValueError("Expected one package metadata record in the wheel.")
        metadata = BytesParser().parsebytes(archive.read(metadata_files[0]))
        wheel = BytesParser().parsebytes(archive.read(wheel_files[0]))
        if wheel.get_all("Tag", []) != [expected_tag] or not path.name.endswith("-" + expected_tag + ".whl"):
            raise ValueError("Wheel filename/metadata tags do not match the selected Python/platform.")
        if metadata["Name"].lower().replace("_", "-") != "pygwb":
            raise ValueError("The built artifact is not a pygwb wheel.")
        for command in ("pygwb_pipe", "pygwb_combine", "pygwb_stats",
                        "pygwb_html", "pygwb_create_isotropic_workflow"):
            if not any(name.endswith(".data/scripts/" + command) for name in names):
                raise ValueError("Wheel is missing CLI: " + command)
        workflow = archive.read("pygwb/workflow.py")
        if workflow != (snapshot / "pygwb/workflow.py").read_bytes():
            raise ValueError("Wheel workflow.py differs from the selected source.")
        return {
            "name": metadata["Name"],
            "version": metadata["Version"],
            "tags": wheel.get_all("Tag", []),
            "pure_python": wheel["Root-Is-Purelib"].lower() == "true",
            "workflow_sha256": hashlib.sha256(workflow).hexdigest(),
        }


def resolve_manifest(manifest_path, version):
    manifest_path = Path(manifest_path).expanduser().resolve(strict=True)
    index = json.loads(manifest_path.read_text())
    entry = None
    if "wheels" in index:
        entry = index["wheels"][version]
        child = (manifest_path.parent / entry["manifest"]).resolve(strict=True)
        if manifest_path.parent not in child.parents:
            raise ValueError("Batch manifest path escapes its build directory.")
        data = json.loads(child.read_text())
        if data["source_commit"] != index["source_commit"]:
            raise ValueError("Batch and wheel manifests have different source commits.")
    else:
        child, data = manifest_path, index
    if data["python"]["major_minor"] != version:
        raise ValueError("Wheel manifest Python version does not match " + version)
    expected_tag = "cp" + version.replace(".", "") + "-none-linux_x86_64"
    wheel = (child.parent / data["wheel"]["path"]).resolve(strict=True)
    if child.parent not in wheel.parents:
        raise ValueError("Wheel path escapes its build directory.")
    digest = data["wheel"]["sha256"]
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != digest:
        raise ValueError("Wheel SHA256 differs from its manifest.")
    if not wheel.name.endswith("-" + expected_tag + ".whl"):
        raise ValueError("Wheel filename does not match " + expected_tag)
    with zipfile.ZipFile(str(wheel)) as archive:
        records = [name for name in archive.namelist() if name.endswith(".dist-info/WHEEL")]
        if len(records) != 1:
            raise ValueError("Invalid wheel metadata.")
        metadata = BytesParser().parsebytes(archive.read(records[0]))
        package_records = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(package_records) != 1:
            raise ValueError("Invalid package metadata.")
        package = BytesParser().parsebytes(archive.read(package_records[0]))
        if package["Name"].lower().replace("_", "-") != "pygwb":
            raise ValueError("Manifest artifact is not pygwb.")
        if metadata.get_all("Tag", []) != [expected_tag]:
            raise ValueError("Wheel metadata does not match " + expected_tag)
    if entry is not None:
        indexed_path = (manifest_path.parent / entry["path"]).resolve(strict=True)
        if indexed_path != wheel or entry["sha256"] != digest:
            raise ValueError("Batch index and child wheel record disagree.")
    return wheel, digest


def build_batch(args, source, commit, epoch, parser):
    if args.python_executable:
        parser.error("Use --python311/--python312 with all.")
    versions = ("3.11", "3.12")
    try:
        interpreters = {
            version: choose_python(version, getattr(args, "python" + version.replace(".", "")))
            for version in versions
        }
    except ValueError as error:
        parser.error(str(error))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + str(os.getpid())
    requested = (args.output_dir or HERE / "wheels/builds" / ("all-" + stamp)).expanduser()
    output = requested.resolve()
    config = {
        "mode": "batch", "source": str(source), "source_commit": commit,
        "source_date_epoch": int(epoch), "python_versions": interpreters,
        "output_dir": str(output), "uncommitted_changes_included": False,
    }
    print(json.dumps(config, indent=2), flush=True)
    if args.show_config:
        return
    for version, info in interpreters.items():
        missing = [name for name in REQUIRED_TOOLS if not info["tools"][name]]
        if missing:
            parser.error("Missing build tools for " + version + ": " + ", ".join(missing))
    if output.exists() or requested.is_symlink():
        parser.error("Use a new --output-dir; existing builds are not overwritten.")
    output.mkdir(parents=True, exist_ok=False)
    wheels = {}
    for version in versions:
        child = output / ("py" + version.replace(".", ""))
        subprocess.run([
            sys.executable, "-B", str(Path(__file__).resolve()), version,
            "--python", interpreters[version]["executable"],
            "--source", str(source), "--ref", commit, "--output-dir", str(child),
        ], check=True)
        manifest_path = child / "manifest.json"
        wheel, digest = resolve_manifest(manifest_path, version)
        wheels[version] = {
            "manifest": str(manifest_path.relative_to(output)),
            "path": str(wheel.relative_to(output)), "sha256": digest,
        }
    config.update({"built_utc": datetime.now(timezone.utc).isoformat(), "wheels": wheels})
    (output / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Batch manifest: " + str(output / "manifest.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python_version", nargs="?", default="3.12", choices=("3.11", "3.12", "all"))
    parser.add_argument("--python", dest="python_executable",
                        help="Existing build interpreter; must match the selected version.")
    for suffix in ("311", "312"):
        parser.add_argument("--python" + suffix, help="Build interpreter for batch Python " + suffix + ".")
    parser.add_argument("--resolve-manifest", type=Path,
                        help="Select an existing wheel for this Python; print path and SHA256 only.")
    parser.add_argument("--source", type=Path, default=HERE.parents[2],
                        help="Local pygwb Git checkout (default: this repository).")
    parser.add_argument("--ref", default="HEAD",
                        help="Committed Git revision to build (default: HEAD; excludes uncommitted changes).")
    parser.add_argument("--output-dir", type=Path,
                        help="New build directory; existing paths are refused.")
    parser.add_argument("--show-config", action="store_true",
                        help="Inspect paths, revision, and build tools only; create nothing.")
    args = parser.parse_args()
    if args.resolve_manifest:
        if args.python_version == "all":
            parser.error("Manifest selection requires one Python version.")
        try:
            wheel, digest = resolve_manifest(args.resolve_manifest, args.python_version)
        except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
            parser.error(str(error))
        print(str(wheel))
        print(digest)
        return
    if args.python_version != "all" and any(getattr(args, "python" + suffix) for suffix in ("311", "312")):
        parser.error("--python311/--python312 are for all; use --python for one version.")

    source = args.source.expanduser().resolve()
    if not source.is_dir():
        parser.error("--source must be an existing local Git checkout.")
    try:
        source = Path(git(source, "rev-parse", "--show-toplevel")).resolve()
        commit = git(source, "rev-parse", "--verify", "--end-of-options", args.ref + "^{commit}")
        epoch = git(source, "show", "-s", "--format=%ct", commit)
        for filename in ("pyproject.toml", "setup.py", "pygwb/workflow.py"):
            git(source, "cat-file", "-e", commit + ":" + filename)
        if args.python_version != "all":
            python_info = choose_python(args.python_version, args.python_executable)
    except (ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))

    if args.python_version == "all":
        build_batch(args, source, commit, epoch, parser)
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + str(os.getpid())
    output = (args.output_dir or HERE / "wheels/builds" / ("py" + args.python_version.replace(".", "") + "-" + stamp))
    requested_output = output.expanduser()
    output = requested_output.resolve()
    python_tag = "cp" + args.python_version.replace(".", "")
    platform_tag = python_info["platform_tag"]
    wheel_tag = python_tag + "-none-" + platform_tag
    configuration = {
        "source": str(source), "source_commit": commit, "source_date_epoch": int(epoch),
        "python": python_info, "output_dir": str(output),
        "uncommitted_changes_included": False,
        "wheel_tag": wheel_tag,
    }
    print(json.dumps(configuration, indent=2), flush=True)
    if args.show_config:
        return
    missing = [name for name in REQUIRED_TOOLS if not python_info["tools"][name]]
    if missing:
        parser.error("Missing build tools in selected interpreter: " + ", ".join(missing)
                     + ". Prepare a separate build environment; no packages were installed.")
    if output.exists() or requested_output.is_symlink():
        parser.error("Use a new --output-dir; existing builds are not overwritten.")

    output.mkdir(parents=True, exist_ok=False)
    artifacts = output / "artifacts"
    artifacts.mkdir()
    for name in ("tmp", "cache"):
        (output / name).mkdir()
    snapshot = output / "source"
    environment = os.environ.copy()
    for name in tuple(environment):
        if (name.startswith("PIP_") or name.startswith("SETUPTOOLS_SCM_PRETEND_VERSION")
                or name in ("PYTHONPATH", "PYTHONHOME")):
            environment.pop(name, None)
    environment.update({
        "TMPDIR": str(output / "tmp"),
        "XDG_CACHE_HOME": str(output / "cache"),
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "SOURCE_DATE_EPOCH": epoch,
    })
    log_path = output / "build.log"
    try:
        with log_path.open("w") as log:
            # This local clone reads shared Git objects without changing the source checkout/index.
            subprocess.run(
                ["git", "clone", "--shared", "--no-checkout", "--quiet", "--", str(source), str(snapshot)],
                env=environment, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
            subprocess.run(
                ["git", "-C", str(snapshot), "checkout", "--quiet", "--detach", commit],
                env=environment, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
            subprocess.run(
                [python_info["executable"], "-I", "-B", "-m", "pip", "wheel",
                 "--no-deps", "--no-build-isolation", "--no-index",
                 "--disable-pip-version-check", "--no-cache-dir",
                 "--wheel-dir", str(artifacts), str(snapshot)],
                env=environment, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        wheels = list(artifacts.glob("*.whl"))
        if len(wheels) != 1:
            raise ValueError("Expected exactly one wheel in artifacts/.")
        # wheel tags updates the filename, WHEEL metadata, and RECORD together.
        with log_path.open("a") as log:
            subprocess.run(
                [python_info["executable"], "-I", "-B", "-m", "wheel", "tags",
                 "--python-tag=" + python_tag, "--abi-tag=none",
                 "--platform-tag=" + platform_tag, "--remove", str(wheels[0])],
                env=environment, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        wheels = list(artifacts.glob("*.whl"))
        if len(wheels) != 1:
            raise ValueError("Expected one version-specific wheel after tagging.")
        wheel = wheels[0]
        package = inspect_wheel(wheel, snapshot, wheel_tag)
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        relative_wheel = str(wheel.relative_to(output))
        manifest = dict(configuration)
        manifest.update({
            "built_utc": datetime.now(timezone.utc).isoformat(),
            "package": package,
            "wheel": {"path": relative_wheel, "sha256": digest, "size": wheel.stat().st_size},
            "dependencies_installed": False,
            "build_isolation": False,
        })
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (output / "SHA256SUMS").write_text(digest + "  " + relative_wheel + "\n")
        print("Wheel: " + str(wheel), flush=True)
        print("SHA256: " + digest, flush=True)
        print("Manifest: " + str(output / "manifest.json"), flush=True)
        print("Build complete; no packages were installed and no Condor jobs were submitted.")
    except Exception:
        print("Build failed; preserve " + str(log_path), file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
