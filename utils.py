"""
Audio Utilities
Utilities for MIDI/audio conversion, playback, and analysis
"""

import os
from music21 import stream, converter, instrument
import numpy as np
import json
from pathlib import Path

class AudioProcessor:
    @staticmethod
    def midi_to_wav(midi_file, output_wav=None, sample_rate=44100, 
                     soundfont='/usr/share/sounds/sf2/FluidR3_GM.sf2'):
        """
        Convert MIDI to WAV using FluidSynth audio synthesis.
        Requires: apt-get install fluidsynth fluid-soundfont-gm
        """
        import subprocess
        
        if output_wav is None:
            output_wav = midi_file.replace('.mid', '.wav').replace('.midi', '.wav')
        
        if not os.path.exists(soundfont):
            print(f"SoundFont not found at {soundfont}")
            print("Install with: apt-get install fluidsynth fluid-soundfont-gm")
            return None
        
        try:
            result = subprocess.run(
                ['fluidsynth', '-ni', soundfont, midi_file,
                 '-F', output_wav, '-r', str(sample_rate)],
                capture_output=True, text=True, timeout=120
            )
            
            if result.returncode == 0 and os.path.exists(output_wav):
                print(f"Audio rendered to {output_wav}")
                return output_wav
            else:
                print(f"FluidSynth error: {result.stderr}")
                return None
        except FileNotFoundError:
            print("FluidSynth not installed. Install with:")
            print("  apt-get install fluidsynth fluid-soundfont-gm")
            return None
        except Exception as e:
            print(f"Could not convert to WAV: {e}")
            return None
    
    @staticmethod
    def wav_to_mp3(wav_file, output_mp3=None, bitrate='192k'):
        """Convert WAV to MP3 using ffmpeg (if available)"""
        import subprocess
        
        if output_mp3 is None:
            output_mp3 = wav_file.replace('.wav', '.mp3')
        
        try:
            result = subprocess.run(
                ['ffmpeg', '-y', '-i', wav_file, '-codec:a', 'libmp3lame',
                 '-b:a', bitrate, output_mp3],
                capture_output=True, text=True, timeout=120
            )
            
            if result.returncode == 0 and os.path.exists(output_mp3):
                print(f"MP3 saved to {output_mp3}")
                return output_mp3
            else:
                print(f"ffmpeg error: {result.stderr[-500:]}")
                return None
        except FileNotFoundError:
            print("ffmpeg not installed. Install with: apt-get install ffmpeg")
            return None
        except Exception as e:
            print(f"Could not convert to MP3: {e}")
            return None
    
    @staticmethod
    def analyze_midi(midi_file):
        """Analyze MIDI file and extract statistics"""
        try:
            midi = converter.parse(midi_file)
            
            notes = []
            durations = []
            
            for element in midi.flatten().notesAndRests:
                if hasattr(element, 'pitch'):
                    notes.append(str(element.pitch))
                    durations.append(element.quarterLength)
            
            analysis = {
                'file': midi_file,
                'total_notes': len(notes),
                'unique_notes': len(set(notes)),
                'duration_quarters': midi.duration.quarterLength,
                'average_duration': np.mean(durations) if durations else 0,
                'min_pitch': min(notes) if notes else None,
                'max_pitch': max(notes) if notes else None,
                'tempo': 120  # Default
            }
            
            return analysis
        except Exception as e:
            print(f"Error analyzing {midi_file}: {e}")
            return None
    
    @staticmethod
    def merge_midi_files(input_files, output_file='merged.mid'):
        """Merge multiple MIDI files into one"""
        try:
            merged_score = stream.Score()
            
            for i, midi_file in enumerate(input_files):
                midi = converter.parse(midi_file)
                # Create a new part for each file
                part = stream.Part()
                part.instrument = instrument.Piano()
                
                for element in midi.flatten().notesAndRests:
                    part.append(element)
                
                merged_score.append(part)
            
            merged_score.write('midi', fp=output_file)
            print(f"Merged MIDI saved to {output_file}")
            return output_file
        except Exception as e:
            print(f"Error merging MIDI files: {e}")
            return None
    
    @staticmethod
    def transpose_midi(input_file, semitones, output_file=None):
        """Transpose MIDI file by specified semitones"""
        if output_file is None:
            output_file = input_file.replace('.mid', f'_transposed_{semitones}.mid')
        
        try:
            midi = converter.parse(input_file)
            
            for element in midi.flatten().notesAndRests:
                if hasattr(element, 'pitch'):
                    element.pitch.octave += semitones // 12
                    element.pitch.pitchClass = (element.pitch.pitchClass + semitones) % 12
            
            midi.write('midi', fp=output_file)
            print(f"Transposed MIDI saved to {output_file}")
            return output_file
        except Exception as e:
            print(f"Error transposing MIDI: {e}")
            return None
    
    @staticmethod
    def extract_midi_metadata(midi_file):
        """Extract metadata from MIDI file"""
        try:
            midi = converter.parse(midi_file)
            
            metadata = {
                'format': 'MIDI',
                'duration': float(midi.duration.quarterLength),
                'instruments': [],
                'time_signature': None,
                'key': None
            }
            
            for element in midi.flatten():
                if isinstance(element, instrument.Instrument):
                    metadata['instruments'].append(element.instrumentName)
            
            print(json.dumps(metadata, indent=2))
            return metadata
        except Exception as e:
            print(f"Error extracting metadata: {e}")
            return None


class MusicStatistics:
    @staticmethod
    def analyze_note_distribution(notes_list):
        """Analyze distribution of notes"""
        from collections import Counter
        
        counts = Counter(notes_list)
        total = len(notes_list)
        
        distribution = {
            note: count / total for note, count in counts.most_common(20)
        }
        
        return distribution
    
    @staticmethod
    def calculate_pitch_range(notes_list):
        """Calculate pitch range of sequence"""
        numeric_pitches = []
        
        for note_str in notes_list:
            try:
                if '.' in note_str:  # Chord
                    pitches = note_str.split('.')
                    numeric_pitches.extend([int(p[1]) for p in pitches])
                elif note_str != 'rest':
                    pitch_class = ord(note_str[0]) - ord('C')
                    octave = int(note_str[-1])
                    numeric_pitches.append(octave * 12 + pitch_class)
            except:
                pass
        
        if numeric_pitches:
            return {
                'min_pitch': min(numeric_pitches),
                'max_pitch': max(numeric_pitches),
                'range': max(numeric_pitches) - min(numeric_pitches)
            }
        return {}
    
    @staticmethod
    def generate_report(midi_file, output_file='analysis_report.json'):
        """Generate comprehensive analysis report"""
        report = {
            'file': midi_file,
            'analysis': AudioProcessor.analyze_midi(midi_file),
            'metadata': AudioProcessor.extract_midi_metadata(midi_file)
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"Report saved to {output_file}")
        return report


def batch_process_midi_files(input_directory, output_directory, operation='analyze'):
    """Process multiple MIDI files"""
    os.makedirs(output_directory, exist_ok=True)
    
    midi_files = list(Path(input_directory).glob('*.mid')) + \
                 list(Path(input_directory).glob('*.midi'))
    
    results = []
    
    for midi_file in midi_files:
        print(f"Processing {midi_file.name}...")
        
        if operation == 'analyze':
            analysis = AudioProcessor.analyze_midi(str(midi_file))
            results.append(analysis)
        
        elif operation == 'metadata':
            metadata = AudioProcessor.extract_midi_metadata(str(midi_file))
            results.append(metadata)
    
    return results


if __name__ == "__main__":
    # Example usage
    print("Audio Utilities Module")
    print("=" * 50)
    
    # Analyze a MIDI file
    print("\nExample: Analyzing MIDI file...")
    # analysis = AudioProcessor.analyze_midi('generated_music.mid')
    # print(json.dumps(analysis, indent=2, default=str))
    
    print("Module loaded successfully. Use functions as needed.")
