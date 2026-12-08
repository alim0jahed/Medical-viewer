"""
main.py — Medical Viewer entry point.
Run with: python main.py
"""
from __future__ import annotations
import sys
from pathlib import Path

_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

def main() -> None:
    from app.application import run
    sys.exit(run())

if __name__ == "__main__":
    main()
