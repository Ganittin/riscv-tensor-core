"""Run the formal proofs with the pip-installed tools.

    python formal/run_formal.py                  every proof in formal/
    python formal/run_formal.py ecc_secded       one .sby file
    python formal/run_formal.py ecc_secded word  one task of it

Needs `pip install -r formal/requirements.txt`. With a native SymbiYosys
install, `sby -f formal/<name>.sby` does the same thing.
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    prefix = Path(sys.prefix)
    # pip puts z3 in <venv>/bin even on Windows, where scripts (yices) go to Scripts/
    os.environ["PATH"] = os.pathsep.join(
        [str(prefix / "Scripts"), str(prefix / "bin"), os.environ["PATH"]])
    try:
        import yowasp_yosys  # noqa: F401
        import yices_solver  # noqa: F401
        import z3  # noqa: F401
    except ImportError as e:
        sys.exit(f"{e}\nInstall with: {sys.executable} -m pip install -r formal/requirements.txt")

    name, tasks = (sys.argv[1:2] or [None])[0], sys.argv[2:]
    files = [HERE / f"{name}.sby"] if name else sorted(HERE.glob("*.sby"))
    failed = []
    for f in files:
        (ROOT / "build" / "formal").mkdir(parents=True, exist_ok=True)
        # relative paths: the WebAssembly tools can't open absolute Windows ones
        code = subprocess.call(
            [sys.executable, "-c", "import sys, yowasp_yosys; sys.exit(yowasp_yosys._run_sby_argv())",
             "-f", "--yosys", "yowasp-yosys", "--smtbmc", "yowasp-yosys-smtbmc",
             "--witness", "yowasp-yosys-witness",
             "--prefix", f"build/formal/{f.stem}", f"formal/{f.name}", *tasks], cwd=ROOT)
        if code:
            failed.append(f.stem)
    print(f"\nFAILED: {', '.join(failed)}" if failed else "\nALL PROOFS PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
