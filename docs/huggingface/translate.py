"""Translate Kazakh sentences with the adjacent Audar model files."""
from __future__ import annotations

import argparse
from pathlib import Path

from kk_ru.inference import AudarTranslator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="*", help="Kazakh sentences; omit for interactive input")
    parser.add_argument("--device", default=None, help="cpu, cuda or mps; default: automatic")
    args = parser.parse_args()
    translator = AudarTranslator.from_pretrained(Path(__file__).resolve().parent, device=args.device)
    if args.texts:
        for result in translator.translate(args.texts):
            print(result)
        return
    print("Audar KK→RU. Enter a Kazakh sentence. Ctrl-D exits.")
    try:
        while True:
            text = input("kk> ").strip()
            if text:
                print(translator.translate([text])[0])
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
