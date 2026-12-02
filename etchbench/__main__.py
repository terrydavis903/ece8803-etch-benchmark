"""CLI: python -m etchbench run | robust | figures."""
import argparse
import sys
from pathlib import Path

from etchbench import robust, runner
from etchbench.runlog import ARMS, spec_dir
from etchbench.sim import SPECS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m etchbench")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run repeats START..START+N-1 of one arm")
    run.add_argument("--arm", required=True, choices=ARMS)
    run.add_argument("--repeats", type=int, required=True)
    run.add_argument("--start", type=int, default=0)
    run.add_argument("--budget", type=int, default=50)
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--fresh", action="store_true")
    run.add_argument("--spec", default="main", choices=SPECS,
                     help="target spec; non-main specs write under OUT/corner/<spec>")

    rob = sub.add_parser("robust", help="re-evaluate each first-pass recipe with fresh random seeds")
    rob.add_argument("--arms", default=",".join(ARMS), help="comma-separated arms (default: all)")
    rob.add_argument("--n", type=int, default=20)
    rob.add_argument("--workers", type=int, default=8)
    rob.add_argument("--threads", type=int, default=4)
    rob.add_argument("--out", type=Path, required=True)

    fig = sub.add_parser("figures", help="write every figure and table")
    fig.add_argument("--out", type=Path, required=True)
    fig.add_argument("--dest", type=Path)
    fig.add_argument("--spec", default="main", choices=SPECS, help="read OUT/corner/<spec> for non-main specs")

    args = parser.parse_args(argv)
    if args.command == "run":
        return runner.run_matrix(args.arm, range(args.start, args.start + args.repeats), args.budget,
                                 args.out, workers=args.workers, threads=args.threads, fresh=args.fresh,
                                 spec_name=args.spec)
    if args.command == "robust":
        arms = args.arms.split(",")
        unknown = [a for a in arms if a not in ARMS]
        if unknown:
            parser.error(f"unknown arms {unknown}; choose from {', '.join(ARMS)}")
        for arm in arms:
            robust.robust_arm(arm, args.out, n=args.n, workers=args.workers, threads=args.threads)
        return 0
    from etchbench import analysis

    src = spec_dir(args.out, args.spec)
    for path in analysis.make_all(src, args.dest or src, SPECS[args.spec]):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
