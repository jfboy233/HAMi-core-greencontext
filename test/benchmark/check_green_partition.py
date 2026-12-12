#!/usr/bin/env python3
"""Empirically check two independent Green Context tenants sharing one ledger.

The shared node-local lease ledger arbitrates observed physical SM IDs.
This is an empirical test, not a driver-level exclusive reservation proof.
"""

import argparse
import concurrent.futures
import os
from pathlib import Path
import subprocess
import tempfile


def observed_ids(output):
    lines = [line[6:] for line in output.splitlines() if line.startswith("SMIDS=")]
    if len(lines) != 1 or not lines[0]:
        raise ValueError("probe did not report SM IDs")
    return {int(value) for value in lines[0].split(",")}


def validate(sets, expected):
    if any(len(ids) != count for ids, count in zip(sets, expected)):
        raise ValueError(f"expected {expected} distinct IDs from probes; "
                         f"observed {[len(ids) for ids in sets]}")
    overlap = sets[0] & sets[1]
    if overlap:
        raise ValueError(f"SM sets overlap: {sorted(overlap)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--gpu", required=True, help="CUDA GPU UUID or ordinal")
    parser.add_argument("--percent-a", type=int, default=50)
    parser.add_argument("--percent-b", type=int, default=50)
    parser.add_argument("--expect-a", required=True, type=int, help="expected rounded SM count")
    parser.add_argument("--expect-b", required=True, type=int, help="expected rounded SM count")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if not (1 <= args.percent_a <= 100 and 1 <= args.percent_b <= 100):
        parser.error("percentages must be in [1,100]")
    if min(args.expect_a, args.expect_b, args.rounds) < 1:
        parser.error("expected SM counts and rounds must be positive")

    with tempfile.TemporaryDirectory(prefix="hami-green-") as tmp:
        for trial in range(args.rounds):
            children = []
            try:
                for index, pct in enumerate((args.percent_a, args.percent_b)):
                    env = os.environ.copy()
                    env.update(
                        CUDA_VISIBLE_DEVICES=args.gpu,
                        LD_PRELOAD=str(args.lib.resolve()),
                        HAMI_SM_BACKEND="green",
                        HAMI_GREEN_LEDGER_DIR=tmp,
                        CUDA_DEVICE_SM_LIMIT=str(pct),
                        CUDA_DEVICE_SM_LIMIT_0=str(pct),
                        CUDA_DEVICE_MEMORY_LIMIT="0",
                        CUDA_DEVICE_MEMORY_LIMIT_0="0",
                        CUDA_DEVICE_MEMORY_SHARED_CACHE=f"{tmp}/group-{index}-{trial}.cache",
                    )
                    children.append(subprocess.Popen([str(args.probe.resolve())],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True, env=env))

                # Wait for both CUDA processes to finish initialization before
                # either submits its sample workload.
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    ready = [pool.submit(child.stdout.readline) for child in children]
                    try:
                        for future in ready:
                            if future.result(timeout=120).strip() != "READY":
                                raise RuntimeError("probe failed before READY")
                    finally:
                        if not all(f.done() for f in ready):
                            for child in children:
                                child.kill()
                for child in children:
                    child.stdin.write("\n")
                    child.stdin.flush()
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(pool.map(lambda child: child.communicate(timeout=120)[0], children))
                if any(child.returncode != 0 for child in children):
                    raise RuntimeError("probe returned a CUDA error")
                sets = [observed_ids(output) for output in results]
                validate(sets, (args.expect_a, args.expect_b))
                print(f"round {trial + 1}: group0={sorted(sets[0])}")
                print(f"round {trial + 1}: group1={sorted(sets[1])}")
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                    child.wait()
    print("PASS: disjoint sampled SM sets; concurrent execution still requires timeline verification.")


if __name__ == "__main__":
    main()
