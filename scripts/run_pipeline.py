import argparse
import os
import sys

#permission to import from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.parser import load_score
from src.models.baseline import gen_base_performance
from src.renderer import render_to_midi


def main():
    parser = argparse.ArgumentParser(description="Expressive Performance Rendering Pipeline")
    parser.add_argument("--input", required=True, help="input path .musicxml")
    parser.add_argument("--output", required=True, help="output path .mid")
    parser.add_argument("--bpm", type=float, default=100.0, help="base tempo in BPM")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    _, note_array = load_score(args.input)
    params = gen_base_performance(note_array)
    render_to_midi(note_array, params, args.output, bpm=args.bpm)


if __name__ == "__main__":
    main()