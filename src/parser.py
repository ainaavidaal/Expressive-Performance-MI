import partitura as pt


def load_score(xml_path: str):
    """Loads MusicXML and returns the score and its note_array (pitch, duration, onset...)"""
    score = pt.load_musicxml(xml_path)
    note_array = score.note_array(
        include_pitch_spelling=True,
        include_time_signature=True,
    )
    return score, note_array