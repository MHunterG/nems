"""Recheck the dependency closure of precisely the thirty claims with Nanoda."""

import subprocess
import tempfile
from pathlib import Path

from audit import declarations

ROOT = Path(__file__).resolve().parent


def main():
    names = declarations()
    prefix = subprocess.check_output(
        ["lean", "--print-prefix"], cwd=ROOT, text=True
    ).strip()
    checker = Path(prefix) / "bin/nanoda_bin"
    with tempfile.TemporaryFile() as f:
        subprocess.run(
            ["lake", "env", "leanexport", "Nems", "--", *names],
            stdout=f,
            cwd=ROOT,
            check=True,
        )
        f.seek(0)
        subprocess.run([checker, "nanoda.json"], stdin=f, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
