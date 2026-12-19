"""Fuzz the floating-point RTL against numpy, in parallel.

    python tb/fuzz/run_fuzz.py                          1M vectors per unit
    python tb/fuzz/run_fuzz.py -n 10M --dut fp32_add    one unit, longer
    python tb/fuzz/run_fuzz.py --seed 7                 repeat a run

Needs Icarus Verilog and `pip install -r tb/fuzz/requirements.txt`.
The same seed and -n give the same vectors, whatever --jobs is.
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = ROOT / "build" / "fuzz"
SHARDS = 16                      # fixed, so that results don't depend on --jobs

DUTS = {
    "fp16_mul": ["fp16_mul.v"],
    "fp32_add": ["fp32_add.v"],
    "acc_round": ["acc_round.v"],
    "mac_cell": ["fp16_mul.v", "acc_round.v", "mac_cell.v"],
}


def count(text):
    scale = {"k": 10 ** 3, "m": 10 ** 6}.get(text[-1:].lower())
    n = int(float(text[:-1]) * scale) if scale else int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def build(name, rtl):
    from cocotb_tools.runner import get_runner
    # the harness file wraps every unit, so compile in all of their sources
    sources = [rtl / f for f in sorted({f for fs in DUTS.values() for f in fs})]
    out = BUILD / name
    out.mkdir(parents=True, exist_ok=True)
    get_runner("icarus").build(
        sources=sources + [HERE / "fuzz_harness.v"], hdl_toplevel=f"fuzz_{name}",
        build_args=["-g2012"], build_dir=out, always=True, log_file=out / "compile.log")


def run_shard(name, shard, seed, vectors):
    """Returns (tally, error). The tally file only exists if the test finished."""
    from cocotb_tools.runner import get_results, get_runner
    out = BUILD / name / f"shard{shard}"
    out.mkdir(parents=True, exist_ok=True)
    tally = out / "tally.json"
    for old in (tally, out / "results.xml"):
        old.unlink(missing_ok=True)
    error = None
    try:
        xml = get_runner("icarus").test(
            test_module="test_fuzz", testcase=name, hdl_toplevel=f"fuzz_{name}",
            hdl_toplevel_lang="verilog",
            build_dir=BUILD / name, test_dir=out, results_xml=str(out / "results.xml"),
            log_file=out / "sim.log", seed=seed,
            extra_env={"PYTHONPATH": str(HERE), "PYTHONDONTWRITEBYTECODE": "1",
                       "FUZZ_SHARD": str(shard), "FUZZ_SHARDS": str(SHARDS),
                       "FUZZ_SEED": str(seed), "FUZZ_VECTORS": str(vectors)})
        ran, failed = get_results(xml)
        if ran != 1 or failed:
            error = f"{ran} tests ran, {failed} failed"
    except (Exception, SystemExit) as e:
        error = str(e) or type(e).__name__
    return (json.loads(tally.read_text()) if tally.exists() else None), error


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-n", "--vectors", type=count, default=10 ** 6, help="per unit, e.g. 500k or 10M (default 1M)")
    p.add_argument("--dut", action="append", choices=DUTS, help="repeatable; default all")
    p.add_argument("--seed", type=int, help="default: random, printed")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--rtl", type=Path, default=ROOT / "rtl", help="fuzz another copy of rtl/")
    args = p.parse_args()

    if "WindowsApps" in sys.base_prefix:
        sys.exit("This is the Microsoft Store Python, whose DLL Windows won't let the simulator load.\n"
                 "Use a Python from python.org instead (py -0p lists what is installed).")
    try:
        import cocotb_tools.runner  # noqa: F401
        import ref_model
    except ImportError as e:
        sys.exit(f"{e}\nInstall with: {sys.executable} -m pip install -r tb/fuzz/requirements.txt")

    ref_model.self_test()
    names = args.dut or list(DUTS)
    seed = random.SystemRandom().randrange(2 ** 31) if args.seed is None else args.seed
    per_shard = -(-args.vectors // SHARDS)
    print(f"seed {seed}, {args.vectors:,} vectors per unit, {args.jobs} jobs", flush=True)
    start, ok = time.time(), True

    for name in names:
        build(name, args.rtl.resolve())
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {n: [pool.submit(run_shard, n, s, seed, per_shard) for s in range(SHARDS)] for n in names}
        for name in names:
            results = [f.result() for f in futures[name]]
            tallies = [t for t, _ in results if t]
            total = sum(t["vectors"] for t in tallies)
            wrong = sum(t["mismatches"] for t in tallies)
            coverage = {}
            for t in tallies:
                for k, v in t["coverage"].items():
                    coverage[k] = coverage.get(k, 0) + v
            problems = [f"shard {s}: no result ({e}), see {BUILD / name / f'shard{s}' / 'sim.log'}"
                        for s, (t, e) in enumerate(results) if not t]
            problems += [f"shard {s}: {e}" for s, (t, e) in enumerate(results)
                         if t and e and not t["mismatches"]]
            if total < args.vectors:
                problems.append(f"only {total:,} vectors ran")
            # a case that was never hit was never tested (short runs may miss some)
            if args.vectors >= 100_000:
                problems += [f"never hit: {k}" for k, v in coverage.items() if v == 0]
            passed = not wrong and not problems
            ok &= passed
            print(f"\n{'PASS' if passed else 'FAIL'}  {name}: {total:,} vectors, {wrong:,} mismatches")
            for k, v in coverage.items():
                print(f"        {k:<28}{v:>12,}")
            for line in problems[:8] + [e for t in tallies for e in t["examples"]][:8]:
                print(f"      ! {line}")
            sys.stdout.flush()

    print(f"\n{'ALL PASSED' if ok else 'FAILED'} in {time.time() - start:.0f} s"
          + ("" if ok else f" (repeat with --seed {seed} -n {args.vectors})"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
