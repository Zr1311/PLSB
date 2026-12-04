#!/usr/bin/env python3
"""Run the singlepass SNP-based QHap-fast workflow with PLbSB."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from QHap.run import main

    main(workflow="singlepass", solver="PLbSB")
