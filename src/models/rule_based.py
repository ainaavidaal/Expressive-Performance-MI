import numpy as np


def gen_rules(
    note_array,
    base_velocities=None,
    is_staccato= None,
    base_velocity: int = 56, #ara aprox mezzo-piano/mezzo-forte (ajustar)
    melody_boost: int = 16, #suma +16 a les notes més agudes
    metric_accent: int = 4, # suma +4 a les notes d'inici compàs (ajustar, baixar pq sona una mica robòtic)
    phrase_len_beats: float = 8.0, # longitud de frase en beats (ajustar segons la peça)
    rubato_strength: float = 0.06, 
    final_rit_beats: float = 0.0, #apujar per un final més lent, baixar per un final més ràpid
    duration_ratio: float = 0.92,
    staccato_ratio: float = 0.50,
    staccato_boost: int = 3,
):
    """gen parms using basic music rules"""
    n_notes = len(note_array)   
    onsets = note_array["onset_beat"]
    pitches = note_array["pitch"]
    total_beats = np.max(onsets + note_array["duration_beat"])

    if base_velocities is not None:
        velocity = np.array(base_velocities, dtype=float)
    else:
        velocity = np.full(n_notes, float(base_velocity), dtype=float)

    #highlight highest pitch in each chord
    unique_onsets = np.unique(onsets)
    for t in unique_onsets:
        idx = np.where(onsets == t)[0]
        if len(idx) > 1:
            top_note_idx = idx[np.argmax(pitches[idx])]
            velocity[top_note_idx] += melody_boost
            #smooth lower notes in the chord
            other_idx = idx[idx != top_note_idx]
            velocity[other_idx] -= melody_boost * 0.35

    #highlight metric accents (strong beats)
    beats_per_bar = note_array["ts_beats"] if "ts_beats" in note_array.dtype.names else 4
    beat_in_bar = np.mod(onsets, beats_per_bar)
    velocity[beat_in_bar < 0.01] += metric_accent

    # 3. Arco de fraseo (dinámica: suave -> intenso -> suave)
    phrase_pos = np.mod(onsets, phrase_len_beats) / phrase_len_beats  # [0, 1]
    phrase_arch = np.sin(np.pi * phrase_pos)  # 0 en extremos, 1 en el centro
    velocity += (phrase_arch - 0.5) * 18.0

    # 4. Rubato de frase + ritardando final (calculado integrando un factor de tempo)
    # Integramos en pequeños pasos de tiempo para que las notas simultáneas no se separen
    dt = 0.05
    grid_beats = np.arange(0.0, total_beats + dt, dt)
    grid_phrase_pos = np.mod(grid_beats, phrase_len_beats) / phrase_len_beats
    # Factor de estiramiento temporal (>1 es más lento, <1 es más rápido)
    tempo_stretch = 1.0 - rubato_strength * np.sin(np.pi * grid_phrase_pos)

    if final_rit_beats > 0:
        dist_to_end = total_beats - grid_beats
        in_final_rit = dist_to_end < final_rit_beats
        if np.any(in_final_rit):
            rit_progress = 1.0 - (dist_to_end[in_final_rit] / final_rit_beats)
            tempo_stretch[in_final_rit] += 0.25 * (rit_progress ** 2)

    offset_grid = np.cumsum((tempo_stretch - 1.0) * dt)
    onset_offset_sec = np.interp(onsets, grid_beats, offset_grid)

    # Articulación un poco más separada para claridad (sin embarrar los pasajes rápidos)
    duration_ratio = np.full(n_notes, duration_ratio, dtype=float)
    if is_staccato is not None:
        duration_ratio[is_staccato] = staccato_ratio
        velocity[is_staccato] += staccato_boost

#returns 3 params
    return {
        "velocity": np.clip(np.round(velocity), 1, 127).astype(int),
        "onset_offset_sec": onset_offset_sec, #desp temporal en segons
        "duration_ratio": duration_ratio, #multiplies duration by this factor (1.0 = no change)
    }