import os
import joblib
import numpy as np
import partitura as pt


def extract_note_features(note_array):
    """
    Extract a feature matrix for each note.
    Works the same for training (Vienna 4x22) and inference (Tuileries).
    """
    onsets = note_array["onset_beat"]
    durations = note_array["duration_beat"]
    pitches = note_array["pitch"]
    n_notes = len(note_array)

    pitch_norm = (pitches - 60.0) / 12.0

    dur_log = np.log1p(np.maximum(0.0, durations))

    #bar position
    beats_per_bar = (
        note_array["ts_beats"] if "ts_beats" in note_array.dtype.names else 4.0
    )
    beat_in_bar = np.mod(onsets, beats_per_bar) / beats_per_bar
    beat_sin = np.sin(2.0 * np.pi * beat_in_bar)
    beat_cos = np.cos(2.0 * np.pi * beat_in_bar)

    #melody detection
    is_top = np.zeros(n_notes, dtype=float)
    is_bottom = np.zeros(n_notes, dtype=float)
    for t in np.unique(onsets):
        idx = np.where(onsets == t)[0]
        if len(idx) > 1:
            is_top[idx[np.argmax(pitches[idx])]] = 1.0
            is_bottom[idx[np.argmin(pitches[idx])]] = 1.0
        else:
            is_top[idx[0]] = 1.0

    #pitch difference
    pitch_diff_prev = np.zeros(n_notes, dtype=float)
    if n_notes > 1:
        pitch_diff_prev[1:] = (pitches[1:] - pitches[:-1]) / 12.0

    X = np.column_stack([
        pitch_norm,
        dur_log,
        beat_sin,
        beat_cos,
        is_top,
        is_bottom,
        pitch_diff_prev,
    ])
    return X #matrix


def predict_ml_velocity_residual(note_array, model_path: str = "weights/ml_model.pkl"):
    """
    Predicts the velocity residual using a pre-trained ML model.
    """

    model = joblib.load(model_path)
    X = extract_note_features(note_array)
    vel_residual = model.predict(X)

    #limit to avoid extreme velocities
    return np.clip(vel_residual, -20.0, 20.0)