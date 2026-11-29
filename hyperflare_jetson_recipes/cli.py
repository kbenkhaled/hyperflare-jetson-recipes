# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Command-line entrypoint for Hyperflare Jetson recipes."""

import os
from pathlib import Path

# Keep cuBLAS/cuBLASLt from reserving 20-40 MiB of workspace slabs on Jetson's 8 GB unified memory.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":0:0")
os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "0")

from ignition.cli import main as ignition_main

from .recipes import recipes


def main(argv=None) -> int:
    package_root = Path(__file__).resolve().parent
    return ignition_main(
        argv,
        recipes=recipes(),
        prog="ignition-jetson",
        source_roots=(("hyperflare_jetson_recipes", package_root),),
    )


if __name__ == "__main__":
    raise SystemExit(main())
