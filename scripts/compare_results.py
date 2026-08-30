"""Compare experiment results across different runs.

Collects evaluation CSV files and generates comparison tables.

Usage::

    python scripts/compare_results.py --results-dir results
    python scripts/compare_results.py --results-dir results --output comparison.md
"""

from __future__ import annotations

import argparse

from polymertl.utils.comparison import collect_results, generate_comparison_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare experiment results")
    parser.add_argument(
        "--results-dir", type=str, default="results", help="Directory with result CSVs"
    )
    parser.add_argument("--output", type=str, default=None, help="Output file path (.csv or .md)")
    parser.add_argument(
        "--group-by",
        type=str,
        nargs="+",
        default=None,
        help="Columns to group by",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=None,
        help="Metrics to include",
    )
    args = parser.parse_args()

    df = collect_results(args.results_dir)
    if df.empty:
        print(f"No result files found in {args.results_dir}")
        return

    print(f"Collected {len(df)} result rows from {args.results_dir}\n")

    table = generate_comparison_table(
        df,
        group_by=args.group_by,
        metrics=args.metrics,
        output_path=args.output,
    )
    print(table)

    if args.output:
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
