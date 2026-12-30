import argparse
import os
import sys

#permission to import from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.parser import load_score
from src.models.baseline import gen_base_performance
from src.models.mixed_model import gen_hybrid
from src.renderer import render_to_midi
from src.models.rule_based import gen_rules
from src.features import extract_dynamics, extract_staccato


def main():
    parser = argparse.ArgumentParser(description="Expressive Performance Rendering Pipeline")
    parser.add_argument("--input", required=True, help="input path .musicxml")
    parser.add_argument("--output", required=True, help="output path .mid")
    parser.add_argument("--bpm", type=float, default=130.0, help="base tempo in BPM")
    parser.add_argument("--model", choices=["baseline", "rule_based", "hybrid"], default="baseline", help="model to generate expressive params")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    _, note_array = load_score(args.input)
    if args.model == "rule_based":
        base_vels = extract_dynamics(args.input, note_array)
        is_staccato = extract_staccato(args.input, note_array)
        params = gen_rules(note_array, base_velocities = base_vels, is_staccato = is_staccato)
    elif args.model == "hybrid":
        base_vels = extract_dynamics(args.input, note_array)
        is_staccato = extract_staccato(args.input, note_array)
        params = gen_hybrid(
            note_array,
            base_velocities=base_vels,
            is_staccato=is_staccato,
            ml_weight=0.35,
        )
    else:
        params = gen_base_performance(note_array)
    render_to_midi(note_array, params, args.output, bpm=args.bpm)


if __name__ == "__main__":
    main()