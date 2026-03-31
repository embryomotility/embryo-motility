#!/usr/bin/env python3
"""
Compare two numpy arrays for equivalence.

Usage:
    python test/compare_arrays.py <array_a> <array_b> [--reshape]

Arguments:
    array_a   Path to first .npy file
    array_b   Path to second .npy file

Options:
    --reshape   Flatten both arrays to 2D before comparing (e.g. (N,M,K) -> (N*M,K))
"""

import argparse
import numpy as np


def compare(path_a, path_b, reshape=False):
    a = np.load(path_a)
    b = np.load(path_b)

    print(f"a: shape={a.shape}, dtype={a.dtype}")
    print(f"b: shape={b.shape}, dtype={b.dtype}")

    if reshape:
        a = a.reshape(-1, a.shape[-1])
        b = b.reshape(-1, b.shape[-1])
        print(f"After reshape — a: {a.shape}, b: {b.shape}")

    if a.shape != b.shape:
        print("SHAPES DIFFER — cannot compare")
        return

    equal = np.array_equal(a, b)
    allclose = np.allclose(a.astype(float), b.astype(float), equal_nan=True)

    print(f"Equal:    {equal}")
    print(f"Allclose: {allclose}")

    if not equal:
        diff = np.abs(a.astype(float) - b.astype(float))
        n_diff = np.sum(~np.isclose(a.astype(float), b.astype(float), equal_nan=True))
        print(f"Max diff: {diff.max()}")
        print(f"Mean diff (all elements): {diff.mean()}")
        print(f"N differing: {n_diff} / {a.size} ({100 * n_diff / a.size:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("array_a", help="Path to first .npy file")
    parser.add_argument("array_b", help="Path to second .npy file")
    parser.add_argument("--reshape", action="store_true",
                        help="Reshape both arrays to 2D before comparing")
    args = parser.parse_args()
    compare(args.array_a, args.array_b, reshape=args.reshape)
