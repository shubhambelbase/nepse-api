#!/usr/bin/env python3
"""Create API index.json for GitHub Pages."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from main import create_api_index


def main():
    data_path = Path("data")
    data_path.mkdir(parents=True, exist_ok=True)
    create_api_index(data_path)


if __name__ == "__main__":
    main()
