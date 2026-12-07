"""支持 `python -m entry` 执行 CLI。"""

from entry.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
