"""
run_all.py — Run all 3 EDA analyses in one command.
Usage: python run_all.py
"""

import time
from utils import print_section


def main():
    print_section("EDA PORTFOLIO — RUNNING ALL ANALYSES")
    start = time.time()

    # ── 1. Titanic ─────────────────────────────────────────────────────────────
    print("\n[1/3] Starting Titanic Analysis...")
    from titanic_eda import run as run_titanic
    run_titanic()

    # ── 2. Netflix ─────────────────────────────────────────────────────────────
    print("\n[2/3] Starting Netflix Analysis...")
    from netflix_eda import run as run_netflix
    run_netflix()

    # ── 3. IPL ─────────────────────────────────────────────────────────────────
    print("\n[3/3] Starting IPL Analysis...")
    from ipl_eda import run as run_ipl
    run_ipl()

    # ── Summary ────────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    print_section("ALL ANALYSES COMPLETE")
    print("  Charts saved to:")
    print("    outputs/titanic/   (10 plots)")
    print("    outputs/netflix/   ( 6 plots)")
    print("    outputs/ipl/       ( 7 plots)")
    print(f"\n  Total plots : 23")
    print(f"  Total time  : {elapsed:.1f}s")
    print("\nOpen the outputs/ folder to see all visualizations!")


if __name__ == "__main__":
    main()
