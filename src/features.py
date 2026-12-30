import xml.etree.ElementTree as ET
import numpy as np

DYNAMIC_TO_VELOCITY = {
    "ppp": 24,
    "pp": 37,
    "p": 54,
    "mp": 68,
    "mf": 84,
    "f": 98,
    "ff": 112,
    "fff": 124,
}


def extract_dynamics(xml_path: str, note_array, default_velocity: int = 58):
    """Extract dynamics from musicxml"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    dyn_events = []  # (beat_pos, velocity)
    divisions = 1
    current_beat = 0.0

    part = root.find("part")
    if part is not None:
        for measure in part.findall("measure"):
            measure_start_beat = current_beat
            measure_pos = 0.0  #position

            for elem in measure:
                tag = elem.tag
                if tag == "attributes":
                    div = elem.find("divisions")
                    if div is not None and div.text:
                        divisions = int(div.text)

                elif tag == "direction":
                    #search for dynamics
                    dyn_elem = elem.find(".//dynamics")
                    if dyn_elem is not None and len(dyn_elem) > 0:
                        dyn_tag = dyn_elem[0].tag.strip().lower()
                        if dyn_tag in DYNAMIC_TO_VELOCITY:
                            beat_pos = measure_start_beat + (measure_pos / divisions)
                            dyn_events.append((float(beat_pos), DYNAMIC_TO_VELOCITY[dyn_tag]))

                elif tag == "note":
                    if elem.find("chord") is None:
                        dur = elem.find("duration")
                        if dur is not None and dur.text:
                            measure_pos += float(dur.text)

                elif tag == "backup":
                    dur = elem.find("duration")
                    if dur is not None and dur.text:
                        measure_pos -= float(dur.text)

                elif tag == "forward":
                    dur = elem.find("duration")
                    if dur is not None and dur.text:
                        measure_pos += float(dur.text)

            #next bar
            current_beat = measure_start_beat + 4.0

    dyn_events.sort(key=lambda x: x[0])

    onsets = note_array["onset_beat"]
    base_velocities = np.full(len(note_array), float(default_velocity))

    if dyn_events:
        for i, onset in enumerate(onsets):
            current_vel = float(default_velocity)
            for dyn_beat, dyn_vel in dyn_events:
                if dyn_beat <= onset + 1e-4:
                    current_vel = float(dyn_vel)
                else:
                    break
            base_velocities[i] = current_vel
        print(f"Dynamics ({len(dyn_events)}): {dyn_events}")
    else:
        print("No dynamics were found")

    return base_velocities

def extract_staccato(xml_path: str, note_array):
    """Extract staccato from musicxml."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    staccato_ids = set()
    for note_elem in root.findall(".//note"):
        note_id = note_elem.attrib.get("id")
        if note_id and note_elem.find(".//articulations/staccato") is not None:
            staccato_ids.add(note_id)

    is_staccato = np.array([nid in staccato_ids for nid in note_array["id"]], dtype=bool)
    print(f"Staccato notes: {int(np.sum(is_staccato))} / {len(note_array)}")
    return is_staccato