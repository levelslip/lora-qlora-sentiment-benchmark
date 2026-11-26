#!/usr/bin/env python3
"""Execute one or more experiment notebooks headlessly (ideal for Vast.ai / SSH sessions) and save outputs in-place."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_nb(nb_path: Path, skip_pip: bool, timeout: int) -> None:
    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")

    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(nb_path, as_version=4)
    if skip_pip:
        for cell in nb.cells:
            if cell.cell_type == "code" and cell.source.lstrip().startswith("%pip "):
                cell.source = "# skipped %pip via --skip-pip\n" + "\n".join(
                    f"# {line}" for line in cell.source.splitlines()
                )

    print(f"==> Executing {nb_path} (timeout={timeout}s)...")
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3")
    client.execute()
    nbformat.write(nb, nb_path)
    print(f"==> Finished {nb_path} cleanly.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute experiment notebooks headlessly and persist outputs.")
    parser.add_argument("notebooks", nargs="+", type=Path, help="Notebook paths to execute sequentially.")
    parser.add_argument("--skip-pip", action="store_true", help="Skip %pip install cells when deps are already installed.")
    parser.add_argument("--timeout", type=int, default=21600, help="Per-cell execution timeout in seconds (default: 21600 = 6h).")
    args = parser.parse_args()

    try:
        import nbclient  # noqa: F401
        import nbformat  # noqa: F401
    except ImportError:
        print("Installing nbclient nbformat ipykernel for headless execution...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nbclient", "nbformat", "ipykernel"])

    if not os.environ.get("HF_TOKEN"):
        print("[INFO] Env HF_TOKEN belum diset; model gated (Llama-3.2-1B) membutuhkan HF_TOKEN atau `hf auth login`.")

    for nb in args.notebooks:
        run_nb(nb, skip_pip=args.skip_pip, timeout=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
