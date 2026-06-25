"""
Music Generator
Generates new music sequences using trained model
"""

import numpy as np
import pickle
from tensorflow import keras
from music21 import stream, note, chord, instrument, tempo, meter

class MusicSequenceGenerator:
    def __init__(self, model_path, preprocessing_data_path):
        self.model = keras.models.load_model(model_path)
        
        # Load preprocessing data
        with open(preprocessing_data_path, 'rb') as f:
            data = pickle.load(f)
        
        self.int_to_note = data['int_to_note']
        self.note_to_int = data['note_to_int']
        self.notes_list = data['notes_list']
        self.n_unique_notes = len(self.int_to_note)
        
        print(f"Generator initialized with {self.n_unique_notes} unique notes")
    
    def generate_sequence(self, seed_sequence=None, length=100, temperature=1.0):
        """
        Generate a new sequence of notes
        
        Args:
            seed_sequence: Starting sequence (list of ints). If None, random start
            length: Number of notes to generate
            temperature: Controls randomness (0=deterministic, >1=more random)
        """
        if seed_sequence is None:
            # Start with a random note
            seed_idx = np.random.randint(0, len(self.notes_list))
            seed_sequence = [self.note_to_int.get(self.notes_list[seed_idx], 0)]
        
        generated = list(seed_sequence)
        
        for i in range(length):
            # Prepare input
            input_seq = np.array(generated[-64:])  # Last 64 notes
            input_seq = input_seq / float(self.n_unique_notes)
            input_seq = np.reshape(input_seq, (1, len(input_seq), 1))
            
            # Pad if necessary
            if len(input_seq[0]) < 64:
                pad_length = 64 - len(input_seq[0])
                input_seq = np.pad(input_seq, ((0, 0), (pad_length, 0), (0, 0)), mode='constant')
            
            # Predict next note
            prediction = self.model.predict(input_seq, verbose=0)
            
            # Apply temperature
            prediction = prediction[0] ** (1.0 / temperature)
            prediction = prediction / np.sum(prediction)
            
            # Sample from distribution
            next_note_idx = np.random.choice(len(prediction), p=prediction)
            generated.append(next_note_idx)
        
        return generated
    
    def convert_sequence_to_notes(self, sequence):
        """Convert integer sequence to note names"""
        notes = []
        for note_idx in sequence:
            if note_idx in self.int_to_note:
                notes.append(self.int_to_note[note_idx])
            else:
                notes.append('C4')  # Default note
        
        return notes
    
    def sequence_to_midi(self, sequence, tempo_bpm=120, output_file='generated_music.mid'):
        """
        Convert note sequence to MIDI file
        
        Args:
            sequence: List of integers or note names
            tempo_bpm: Tempo in beats per minute
            output_file: Output MIDI file path
        """
        # Convert to notes if needed
        if isinstance(sequence[0], (int, np.integer)):
            notes_list = self.convert_sequence_to_notes(sequence)
        else:
            notes_list = sequence
        
        # Create music score
        score = stream.Score()
        part = stream.Part()
        part.instrument = instrument.Piano()
        part.append(meter.TimeSignature('4/4'))
        part.append(tempo.MetronomeMark(number=tempo_bpm))
        
        # Convert notes to music21 objects
        for note_str in notes_list:
            try:
                if '.' in note_str:  # Chord
                    chord_notes = note_str.split('.')
                    chord_obj = chord.Chord(chord_notes, quarterLength=0.5)
                    part.append(chord_obj)
                elif note_str == 'rest':
                    part.append(note.Rest(quarterLength=0.5))
                else:  # Single note
                    n = note.Note(note_str, quarterLength=0.5)
                    part.append(n)
            except:
                # Default to C4 if error
                part.append(note.Note('C4', quarterLength=0.5))
        
        score.append(part)
        score.write('midi', fp=output_file)
        print(f"MIDI file saved to {output_file}")
        
        return output_file
    
    def generate_and_save_music(self, filename='generated_music.mid', 
                                length=200, temperature=0.8, seed=None):
        """
        Full pipeline: generate sequence and save as MIDI
        
        Args:
            filename: Output filename
            length: Number of notes to generate
            temperature: Randomness parameter
            seed: Optional seed sequence
        """
        print(f"Generating {length} notes with temperature={temperature}...")
        sequence = self.generate_sequence(seed, length, temperature)
        
        print(f"Converting to MIDI format...")
        output_path = self.sequence_to_midi(sequence, output_file=filename)
        
        return output_path, sequence
    
    def generate_variations(self, base_sequence, num_variations=3, 
                           variation_length=100, temperature=0.8):
        """Generate multiple variations of a sequence"""
        variations = []
        
        for i in range(num_variations):
            print(f"Generating variation {i+1}/{num_variations}...")
            
            # Use middle of base sequence as seed
            seed_idx = len(base_sequence) // 2
            seed = base_sequence[seed_idx:seed_idx+32]
            
            # Generate variation
            variation = self.generate_sequence(seed, variation_length, temperature)
            variations.append(variation)
            
            # Save variation
            filename = f'variation_{i+1}.mid'
            self.sequence_to_midi(variation, output_file=filename)
        
        return variations


def generate_multiple_styles(model_path, preprocessing_data_path, output_dir='generated_music'):
    """Generate music in different styles/temperatures"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    generator = MusicSequenceGenerator(model_path, preprocessing_data_path)
    
    styles = {
        'conservative': 0.5,
        'balanced': 0.8,
        'creative': 1.2,
        'experimental': 1.5
    }
    
    for style_name, temperature in styles.items():
        print(f"\nGenerating {style_name} style (temperature={temperature})...")
        filename = f'{output_dir}/music_{style_name}.mid'
        generator.generate_and_save_music(filename, length=150, temperature=temperature)
    
    print(f"\nGenerated music saved to {output_dir}/")


if __name__ == "__main__":
    # Example usage
    try:
        generator = MusicSequenceGenerator(
            'music_model.keras',
            'preprocessing_data.pkl'
        )
        
        # Generate music with different temperatures
        print("Generating conservative music (temperature=0.5)...")
        generator.generate_and_save_music('conservative.mid', length=150, temperature=0.5)
        
        print("\nGenerating balanced music (temperature=0.8)...")
        generator.generate_and_save_music('balanced.mid', length=150, temperature=0.8)
        
        print("\nGenerating creative music (temperature=1.2)...")
        generator.generate_and_save_music('creative.mid', length=150, temperature=1.2)
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please train the model first using model.py")
