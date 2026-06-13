import json
import numpy as np
import librosa
from pidigits import getPi

# ----------------------------------------------------------------------
# Custom mapping from (note_name, octave) -> sequence number
# Based on the user's example: G#=0, A=1, B=2, C=3, D=4, E=5, F=6,
# G#=7, A=8, B=9  → interpreted as two octaves (G#3 to B4)
NOTE_MAP = {
    ("G#", 4): 0,
    ("A",  4): 1,
    ("B",  4): 2,
    ("C",  5): 3,
    ("D",  5): 4,
    ("E",  5): 5,
    ("F",  5): 6,
    ("G#", 5): 7,
    ("A",  5): 8,
    ("B",  5): 9,
}

# ----------------------------------------------------------------------
def midi_to_note_name(midi_number):
    """Convert MIDI number to (note_name, octave). 
    Example: 69 -> ('A', 4). Note names include sharps."""
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    note_name = notes[midi_number % 12]
    octave = midi_number // 12 - 1
    return note_name, octave

def f0_to_midi(f0):
    """Convert fundamental frequency in Hz to MIDI number."""
    if f0 <= 0 or np.isnan(f0):
        return None
    return 12 * np.log2(f0 / 440.0) + 69

def detect_notes(audio_path, hop_length=512, sr=None):
    """
    Load audio, detect fundamental frequency over time, and return a list
    of (time_in_seconds, note_sequence_number) for each detected note.
    Notes shorter than 0.1 seconds are ignored.
    """
    # Load audio (librosa converts to float32, range [-1,1])
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    
    # Estimate pitch using pYIN (probabilistic YIN)
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'),
        sr=sr, hop_length=hop_length
    )
    
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    
    # Group consecutive voiced frames into notes
    notes = []
    current_note_start = None
    current_midi = None
    
    for i, (f, voiced) in enumerate(zip(f0, voiced_flag)):
        midi = f0_to_midi(f) if voiced else None
        if midi is not None and voiced:
            midi_rounded = int(round(midi))
            if current_midi is None:
                # Start a new note
                current_midi = midi_rounded
                current_note_start = times[i]
            elif midi_rounded != current_midi:
                # Note changed: end previous note if duration long enough
                duration = times[i] - current_note_start
                if duration >= 0.1:
                    note_name, octave = midi_to_note_name(current_midi)
                    seq_num = NOTE_MAP.get((note_name, octave), None)
                    if seq_num is not None:
                        notes.append((current_note_start, seq_num))
                # Start new note
                current_midi = midi_rounded
                current_note_start = times[i]
        else:
            # Unvoiced: end current note if any
            if current_midi is not None:
                duration = times[i] - current_note_start
                if duration >= 0.1:
                    note_name, octave = midi_to_note_name(current_midi)
                    seq_num = NOTE_MAP.get((note_name, octave), None)
                    if seq_num is not None:
                        notes.append((current_note_start, seq_num))
                current_midi = None
                current_note_start = None
    
    # Handle note that continues until the end
    if current_midi is not None:
        duration = times[-1] - current_note_start
        if duration >= 0.1:
            note_name, octave = midi_to_note_name(current_midi)
            seq_num = NOTE_MAP.get((note_name, octave), None)
            if seq_num is not None:
                notes.append((current_note_start, seq_num))
    
    return notes

# ----------------------------------------------------------------------
def save_notes_to_json(notes, output_path):
    """Save list of (time, seq_num) to a JSON file."""
    data = [{"time": t, "seq_num": seq} for t, seq in notes]
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

def load_notes_from_json(input_path):
    """Load list of (time, seq_num) from JSON file."""
    with open(input_path, "r") as f:
        data = json.load(f)
    return [(item["time"], item["seq_num"]) for item in data]

# ----------------------------------------------------------------------
def main():
    input_audio = "piano_recording.m4a"   # Change to your .m4a file path
    output_json = "detected_notes.json"
    
    print("Loading audio and detecting notes...")
    try:
        notes = detect_notes(input_audio)
    except Exception as e:
        print(f"Error processing audio: {e}")
        return
    
    if not notes:
        print("No notes detected within the mapping range (G#3 to B4).")
        return
    
    print(f"Detected {len(notes)} notes.")
    save_notes_to_json(notes, output_json)
    print(f"Saved note sequence to {output_json}")
    
    # Read back and print only the sequence numbers
    loaded_notes = load_notes_from_json(output_json)
    seq_numbers = [seq for _, seq in loaded_notes]
    print("\nSequence numbers of notes (in order):")
    print(seq_numbers)

    print("\nFirst digits of PI:")
    print(getPi(len(seq_numbers)))

if __name__ == "__main__":
    main()
