import numpy as np


def gen_base_performance(note_array, base_velocity: int = 64):
    """Returns a base performance with neutral params (tempo, velocity)."""
    n_notes = len(note_array)
    return {
        "velocity": np.full(n_notes, base_velocity, dtype=int),
        "onset_offset_sec": np.zeros(n_notes, dtype=float),
        "duration_ratio": np.ones(n_notes, dtype=float),
    }