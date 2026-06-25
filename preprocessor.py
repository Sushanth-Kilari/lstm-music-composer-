"""
MIDI Data Preprocessor
Converts MIDI files to note sequences suitable for training
"""

import os
import pickle
import numpy as np
from music21 import converter, instrument, note, chord
from pathlib import Path
import json

class MIDIPreprocessor:
    def __init__(self, midi_folder='midi_data'):
        self.midi_folder = midi_folder
        self.note_to_int = {}
        self.int_to_note = {}
        self.notes_list = []
        
    def extract_notes_from_midi(self, file_path):
        """Extract notes and chords from a MIDI file"""
        try:
            midi = converter.parse(file_path)
            notes = []
            
            # Extract all notes and chords
            for element in midi.flatten().notesAndRests:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.pitches))
                elif isinstance(element, note.Rest):
                    notes.append('rest')
            
            return notes
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return []
    
    def create_sample_midi_data(self):
        """Create sample MIDI files for demonstration"""
        os.makedirs(self.midi_folder, exist_ok=True)
        
        from music21 import stream, tempo
        
        # Create sample classical-style MIDI
        score = stream.Score()
        part = stream.Part()
        part.instrument = instrument.Piano()
        
        # Longer melody pattern for training
        notes_pattern = ['C4', 'D4', 'E4', 'F4', 'G4', 'A4', 'B4', 'C5', 
                        'B4', 'A4', 'G4', 'F4', 'E4', 'D4', 'C4']
        
        # Repeat pattern multiple times to create longer piece
        for n in notes_pattern * 10:
            part.append(note.Note(n, quarterLength=0.5))
        
        score.append(part)
        score.write('midi', fp=f'{self.midi_folder}/sample_1.mid')
        
        # Create jazz-style variation
        score2 = stream.Score()
        part2 = stream.Part()
        part2.instrument = instrument.Piano()
        
        jazz_notes = ['C4', 'E4', 'G4', 'A4', 'B4', 'D5', 'F5', 'E5',
                     'C5', 'D5', 'E5', 'C5', 'B4', 'A4', 'G4']
        
        # Repeat for longer piece
        for n in jazz_notes * 10:
            part2.append(note.Note(n, quarterLength=0.5))
        
        score2.append(part2)
        score2.write('midi', fp=f'{self.midi_folder}/sample_2.mid')
        
        print(f"Created sample MIDI files in {self.midi_folder}/")
    
    def preprocess_all_midi_files(self):
        """Preprocess all MIDI files in the folder (recursively, supports genre subfolders)"""
        if not os.path.exists(self.midi_folder):
            print(f"MIDI folder not found. Creating sample data...")
            self.create_sample_midi_data()
        
        midi_files = list(Path(self.midi_folder).rglob('*.mid')) + \
                     list(Path(self.midi_folder).rglob('*.midi'))
        
        if not midi_files:
            print("No MIDI files found. Creating sample data...")
            self.create_sample_midi_data()
            midi_files = list(Path(self.midi_folder).rglob('*.mid')) + \
                         list(Path(self.midi_folder).rglob('*.midi'))
        
        print(f"Found {len(midi_files)} MIDI files")
        
        for file_path in sorted(midi_files):
            print(f"Processing {file_path.relative_to(self.midi_folder)}...")
            notes = self.extract_notes_from_midi(str(file_path))
            self.notes_list.extend(notes)
        
        if not self.notes_list:
            print("Warning: No notes extracted. Check MIDI files.")
            return
        
        print(f"Total notes extracted: {len(self.notes_list)}")
        print(f"Unique notes: {len(set(self.notes_list))}")
        
        return self.notes_list
    
    def create_note_mappings(self):
        """Create mappings between notes and integers"""
        unique_notes = sorted(set(self.notes_list))
        self.note_to_int = {note: idx for idx, note in enumerate(unique_notes)}
        self.int_to_note = {idx: note for note, idx in self.note_to_int.items()}
        
        print(f"Created mappings for {len(unique_notes)} unique notes")
        return self.note_to_int, self.int_to_note
    
    def create_training_sequences(self, sequence_length=64):
        """Create input-output sequences for training"""
        X = []
        y = []
        
        # Convert notes to integers
        notes_int = [self.note_to_int[note] for note in self.notes_list]
        
        # Create sequences
        for i in range(len(notes_int) - sequence_length):
            X.append(notes_int[i:i + sequence_length])
            y.append(notes_int[i + sequence_length])
        
        X = np.array(X)
        y = np.array(y)
        
        # Normalize input
        n_unique_notes = len(self.note_to_int)
        X = X / float(n_unique_notes)
        
        print(f"Created {len(X)} training sequences of length {sequence_length}")
        print(f"Input shape: {X.shape}, Output shape: {y.shape}")
        
        return X, y
    
    def save_preprocessing_data(self, X, y, filename='preprocessing_data.pkl'):
        """Save preprocessed data and mappings"""
        data = {
            'X': X,
            'y': y,
            'note_to_int': self.note_to_int,
            'int_to_note': self.int_to_note,
            'notes_list': self.notes_list
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Saved preprocessing data to {filename}")
        return filename
    
    def load_preprocessing_data(self, filename='preprocessing_data.pkl'):
        """Load preprocessed data"""
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        
        self.X = data['X']
        self.y = data['y']
        self.note_to_int = data['note_to_int']
        self.int_to_note = data['int_to_note']
        self.notes_list = data['notes_list']
        
        print(f"Loaded preprocessing data from {filename}")
        return data


if __name__ == "__main__":
    # Example usage
    preprocessor = MIDIPreprocessor()
    
    # Preprocess MIDI files
    notes = preprocessor.preprocess_all_midi_files()
    
    if notes:
        # Create mappings
        preprocessor.create_note_mappings()
        
        # Create training sequences
        X, y = preprocessor.create_training_sequences(sequence_length=64)
        
        # Save for later use
        preprocessor.save_preprocessing_data(X, y)
