#!/usr/bin/env python
import argparse
import importlib
import importlib.metadata
import os
import pathlib
import sys

MODULES = {
    "LDAStools": None,
    "astropy": "astropy",
    "bilby": "bilby",
    "dynesty": "dynesty",
    "gwdetchar": "gwdetchar",
    "gwpy": "gwpy",
    "gwsumm": "gwsumm",
    "json5": "json5",
    "lal": "lalsuite",
    "lalframe": None,
    "loguru": "loguru",
    "matplotlib": "matplotlib",
    "numpy": "numpy",
    "pandas": "pandas",
    "pycbc": "pycbc",
    "pycondor": "pycondor",
    "pygwb": "pygwb",
    "scipy": "scipy",
    "seaborn": "seaborn",
}

CLIS = (
    "pygwb_create_isotropic_workflow",
    "pygwb_pipe",
    "pygwb_combine",
    "pygwb_stats",
    "pygwb_html",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-python", required=True)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()

    actual_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if actual_python != args.expected_python:
        raise RuntimeError(
            f"Python mismatch: expected {args.expected_python}, got {actual_python}"
        )

    expected_prefix = pathlib.Path(args.prefix).resolve()
    actual_prefix = pathlib.Path(sys.prefix).resolve()
    if actual_prefix != expected_prefix:
        raise RuntimeError(f"Prefix mismatch: expected {expected_prefix}, got {actual_prefix}")

    for module_name, distribution_name in MODULES.items():
        importlib.import_module(module_name)
        version = (
            importlib.metadata.version(distribution_name)
            if distribution_name is not None
            else "conda-managed"
        )
        print(f"IMPORT_OK {module_name} {version}")

    importlib.import_module("pygwb.parameters")
    importlib.import_module("pygwb.workflow")

    from gwpy.timeseries.io.gwf import get_default_gwf_api

    gwf_api = get_default_gwf_api()
    if gwf_api != "framecpp":
        raise RuntimeError(
            f"Wrong default GWF API: expected framecpp, got {gwf_api}"
        )
    print(f"GWF_API_OK {gwf_api}")

    bin_dir = expected_prefix / "bin"
    for cli_name in CLIS:
        cli_path = bin_dir / cli_name
        if not cli_path.is_file() or not os.access(cli_path, os.X_OK):
            raise RuntimeError(f"Missing executable: {cli_path}")
        print(f"CLI_OK {cli_path}")

    print(f"SMOKE_IMPORTS_OK python={actual_python} prefix={actual_prefix}")


if __name__ == "__main__":
    main()
