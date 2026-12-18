#!/usr/bin/env python3
"""Teach Li Ei directly without starting the assistant or any AI model.

Examples:
  python scripts/learn.py "Sam prefers the AC at 24"
  python scripts/learn.py --note "Piper voices" "Amy is a local Piper voice"
  python scripts/learn.py --from-file notes.txt
  python scripts/learn.py --skills
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.config import load_config  # noqa: E402
from modules.learning import LearningStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Add to Li Ei's local knowledge")
    parser.add_argument("text", nargs="*", help="fact or note text")
    parser.add_argument("--note", metavar="TITLE", help="save as a research note")
    parser.add_argument("--from-file", metavar="PATH", help="save a file's contents as a note")
    parser.add_argument("--skills", action="store_true", help="list learned skills and exit")
    args = parser.parse_args()

    cfg = load_config()
    learning = LearningStore(cfg)

    if args.skills:
        skills = learning.list_skills()
        print("\n".join(skills) if skills else "No learned skills yet.")
        return 0

    if args.from_file:
        path = Path(args.from_file).expanduser().resolve()
        if not path.is_file():
            print(f"No such file: {path}", file=sys.stderr)
            return 1
        saved = learning.add_note(path.name, path.read_text(encoding="utf-8", errors="replace"), path.name)
        print("Saved note." if saved else "Could not save note.")
        return 0 if saved else 1

    text = " ".join(args.text).strip()
    if not text:
        parser.error("give some text, --note TITLE, --from-file PATH or --skills")

    if args.note:
        saved = learning.add_note(args.note, text)
        print("Saved note." if saved else "Could not save note.")
        return 0 if saved else 1

    saved = learning.learn_fact(text)
    print(f"Learned: {saved}" if saved else "Nothing learned (empty or duplicate).")
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
