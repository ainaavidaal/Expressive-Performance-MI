import partitura as pt
import numpy as np


def render_to_midi(
    note_array,
    params: dict,
    output_path: str,
    bpm: float = 100.0,
):
    """generates MIDI file with the score and the expressive params"""
    sec_per_beat = 60.0 / bpm

    #performance array
    perf_dtype = [
        ("onset_sec", "f4"),
        ("duration_sec", "f4"),
        ("pitch", "i4"),
        ("velocity", "i4"),
        ("id", "U256"),
    ]
    perf_array = np.zeros(len(note_array), dtype=perf_dtype)

    onsets_sec = note_array["onset_beat"] * sec_per_beat + params["onset_offset_sec"]
    durations_sec = (
        note_array["duration_beat"] * sec_per_beat * params["duration_ratio"]
    )

    perf_array["onset_sec"] = np.maximum(0.0, onsets_sec)
    perf_array["duration_sec"] = np.maximum(0.05, durations_sec)
    perf_array["pitch"] = note_array["pitch"]
    perf_array["velocity"] = np.clip(params["velocity"], 1, 127)
    perf_array["id"] = note_array["id"]

    performed_part = pt.performance.PerformedPart.from_note_array(perf_array)
    pt.save_performance_midi(performed_part, output_path)
    print(f"MIDI saved in: {output_path}")