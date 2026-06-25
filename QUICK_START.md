# AI Music Generation - Quick Reference Guide

## Common Tasks

### 1. Run Complete Pipeline (Easiest)
```bash
python main.py
```
Automatically runs all 4 steps and generates music files.

### 2. Quick Demo (Fastest)
```bash
python main.py --quick
```
Runs a demo with minimal training (good for testing setup).

### 3. Preprocess Your Own MIDI Files

```python
from preprocessor import MIDIPreprocessor

# Place your MIDI files in 'my_music_folder' first
preprocessor = MIDIPreprocessor('my_music_folder')

# Extract and preprocess
notes = preprocessor.preprocess_all_midi_files()
preprocessor.create_note_mappings()

# Create training data
X, y = preprocessor.create_training_sequences(sequence_length=64)

# Save for training
preprocessor.save_preprocessing_data(X, y, 'my_training_data.pkl')
```

### 4. Train Model on Custom Data

```python
from model import MusicGenerationModel
import pickle

# Load your preprocessed data
with open('my_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

X, y = data['X'], data['y']
n_notes = len(data['note_to_int'])

# Train
model = MusicGenerationModel(n_notes, sequence_length=64)
history = model.train(X, y, epochs=100, batch_size=64, model_name='my_model')
```

### 5. Generate Music from Trained Model

```python
from generator import MusicSequenceGenerator

# Use your trained model
generator = MusicSequenceGenerator('my_model.keras', 'my_training_data.pkl')

# Generate single piece
generator.generate_and_save_music('my_song.mid', length=200, temperature=0.8)

# Generate multiple styles
styles = {
    'relaxed': 0.5,
    'normal': 0.8,
    'wild': 1.3
}

for name, temp in styles.items():
    generator.generate_and_save_music(f'{name}.mid', length=200, temperature=temp)
```

### 6. Generate Music Variations

```python
generator = MusicSequenceGenerator('my_model.keras', 'my_training_data.pkl')

# Generate base sequence
base = generator.generate_sequence(length=100)

# Create 5 variations
variations = generator.generate_variations(base, num_variations=5, temperature=0.9)
```

### 7. Analyze Generated Music

```python
from utils import AudioProcessor

# Analyze a MIDI file
analysis = AudioProcessor.analyze_midi('my_song.mid')

print(f"Total notes: {analysis['total_notes']}")
print(f"Unique notes: {analysis['unique_notes']}")
print(f"Duration: {analysis['duration_quarters']} quarter notes")
```

### 8. Merge Multiple MIDI Files

```python
from utils import AudioProcessor

files = ['part1.mid', 'part2.mid', 'part3.mid']
AudioProcessor.merge_midi_files(files, 'full_composition.mid')
```

### 9. Transpose Generated Music

```python
from utils import AudioProcessor

# Transpose up by 5 semitones
AudioProcessor.transpose_midi('original.mid', 5, 'transposed_up.mid')

# Transpose down by 12 semitones (one octave)
AudioProcessor.transpose_midi('original.mid', -12, 'octave_lower.mid')
```

### 10. Extract MIDI Metadata

```python
from utils import AudioProcessor
import json

metadata = AudioProcessor.extract_midi_metadata('song.mid')
print(json.dumps(metadata, indent=2))
```

## Parameter Tuning Guide

### Sequence Length
```python
# Short sequences (faster training, less context)
preprocessor.create_training_sequences(sequence_length=32)

# Medium sequences (balanced)
preprocessor.create_training_sequences(sequence_length=64)

# Long sequences (more context, slower training)
preprocessor.create_training_sequences(sequence_length=128)
```

### Temperature Control
```python
# Very conservative (predictable)
generator.generate_and_save_music('output.mid', temperature=0.3)

# Conservative (safe patterns)
generator.generate_and_save_music('output.mid', temperature=0.5)

# Balanced (recommended)
generator.generate_and_save_music('output.mid', temperature=0.8)

# Creative (novel but coherent)
generator.generate_and_save_music('output.mid', temperature=1.2)

# Experimental (highly random)
generator.generate_and_save_music('output.mid', temperature=1.5)
```

### Model Size
```python
# Smaller model (faster training)
model = MusicGenerationModel(n_notes, 32)  # Short sequences

# Standard model
model = MusicGenerationModel(n_notes, 64)

# Larger model (better quality)
model = MusicGenerationModel(n_notes, 128)  # Long sequences
```

## File Management

### Input Files
```
midi_data/
├── song1.mid
├── song2.mid
└── song3.mid
```

### Output Files (Generated Automatically)
```
music_generation_TIMESTAMP/
├── config.json                 # Configuration used
├── preprocessing_data.pkl      # Processed data
├── preprocessing_stats.json    # Data statistics
├── music_model.keras          # Trained model
├── music_model_best.keras     # Best model checkpoint
├── music_model_history.json   # Training history
├── generated_conservative.mid # Output 1
├── generated_balanced.mid     # Output 2
├── generated_creative.mid     # Output 3
└── generation_analysis.json   # Analysis results
```

## Performance Optimization

### For Faster Training
```python
# Reduce epochs
model.train(X, y, epochs=10)

# Increase batch size
model.train(X, y, batch_size=128)

# Shorter sequences
preprocessor.create_training_sequences(sequence_length=32)

# Fewer LSTM units
# (Edit model.py: change lstm_units=256 to lstm_units=128)
```

### For Better Quality
```python
# More epochs
model.train(X, y, epochs=200)

# Smaller batch size
model.train(X, y, batch_size=16)

# Longer sequences
preprocessor.create_training_sequences(sequence_length=128)

# More training data
# (Add more MIDI files to midi_data/ folder)
```

## Debugging

### Check Model Performance
```python
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
```

### Verify Preprocessing
```python
preprocessor = MIDIPreprocessor()
notes = preprocessor.preprocess_all_midi_files()
print(f"Extracted {len(notes)} total notes")
print(f"Unique notes: {len(set(notes))}")
print(f"Sample notes: {notes[:20]}")
```

### Check Generation
```python
generator = MusicSequenceGenerator('model.keras', 'data.pkl')

# Generate short sequence to test
sequence = generator.generate_sequence(length=20)
print(f"Generated sequence: {sequence}")

# Convert to notes
notes = generator.convert_sequence_to_notes(sequence)
print(f"Generated notes: {notes}")
```

## Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| "No notes extracted" | Check MIDI files are valid; use `converter.parse()` to verify |
| Out of memory | Reduce batch_size or sequence_length |
| Poor generation quality | More training data, more epochs, longer sequences |
| MIDI conversion fails | Validate MIDI files; check note naming (C4, D#5, etc.) |
| Model doesn't improve | Check learning rate, increase epochs, verify data quality |
| Files not saving | Check write permissions, ensure output directory exists |

## Useful Commands

```bash
# Check Python version
python --version

# Install dependencies
pip install -r requirements.txt

# Run with timing
time python main.py

# Monitor GPU usage (if using GPU)
nvidia-smi -l 1

# List generated MIDI files
ls -lah *.mid

# Validate MIDI file with music21
python -c "from music21 import converter; m=converter.parse('test.mid'); print(m)"
```

## Next Steps

1. **Collect Data**: Find MIDI files of music you like
2. **Experiment**: Try different temperatures and configurations
3. **Improve**: Train longer on larger datasets
4. **Integrate**: Use generated melodies in your own compositions
5. **Share**: Export MIDI and convert to audio formats

## Resources

- **Music21 Docs**: http://web.mit.edu/music21/
- **TensorFlow Guide**: https://www.tensorflow.org/learn
- **MIDI Info**: https://en.wikipedia.org/wiki/MIDI
- **Deep Learning**: https://colah.github.io/

---

**Pro Tips:**
- Always backup your trained models before retraining
- Save preprocessing data separately from models
- Use descriptive filenames for experiments
- Monitor training loss to catch overfitting
- Experiment with different random seeds for variation
