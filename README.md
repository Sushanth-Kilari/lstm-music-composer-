# AI Music Generation System

A complete deep learning system for generating original music using LSTM neural networks trained on MIDI data.

## 🎵 Features

- **MIDI Data Preprocessing**: Extract and normalize MIDI files into note sequences
- **Deep Learning Model**: LSTM-based neural network architecture with dropout regularization
- **Music Generation**: Generate new melodies with adjustable creativity (temperature control)
- **MIDI Output**: Convert generated sequences back to playable MIDI files
- **Audio Analysis**: Analyze MIDI files and generated music
- **Style Control**: Generate music in different styles (conservative, balanced, creative, experimental)

## 📋 System Architecture

### 1. **preprocessor.py** - Data Preprocessing
- Reads MIDI files (classical, jazz, etc.)
- Extracts notes, chords, and rests using music21
- Creates integer mappings for notes
- Generates training sequences with sliding window
- Handles both monophonic and polyphonic music

**Key Classes:**
- `MIDIPreprocessor`: Main preprocessing engine
  - `extract_notes_from_midi()`: Extract notes from MIDI files
  - `create_note_mappings()`: Build note-to-integer mappings
  - `create_training_sequences()`: Generate sequences for training
  - `save_preprocessing_data()`: Persist processed data

### 2. **model.py** - Neural Network Model
- LSTM-based sequential model for learning music patterns
- Bidirectional LSTM option for improved context understanding
- Dropout layers for regularization
- Early stopping and model checkpointing

**Key Classes:**
- `MusicGenerationModel`: Model building and training
  - `build_lstm_model()`: Create standard LSTM architecture
  - `build_bidirectional_model()`: Create bidirectional variant
  - `train()`: Train on preprocessed data
  - `evaluate()`: Test model performance

**Model Architecture:**
```
Input (sequence_length, 1)
    ↓
LSTM (256 units) + Dropout(0.2)
    ↓
LSTM (256 units) + Dropout(0.2)
    ↓
LSTM (256 units) + Dropout(0.2)
    ↓
Dense (256) + Dropout(0.2)
    ↓
Dense (n_unique_notes) + Softmax
    ↓
Output (note prediction)
```

### 3. **generator.py** - Music Generation
- Uses trained model to generate new note sequences
- Temperature-based sampling for control over randomness
- Converts integer sequences back to MIDI format
- Supports seed sequences for controlled generation

**Key Classes:**
- `MusicSequenceGenerator`: Generation engine
  - `generate_sequence()`: Generate note sequence
  - `sequence_to_midi()`: Convert to MIDI file
  - `convert_sequence_to_notes()`: Integer to note mapping
  - `generate_variations()`: Create multiple variations

### 4. **utils.py** - Audio Utilities
- MIDI file analysis and statistics
- File format conversion utilities
- Batch processing capabilities
- Music analysis (pitch range, note distribution, etc.)

**Key Classes:**
- `AudioProcessor`: MIDI analysis and processing
- `MusicStatistics`: Statistical analysis of music

### 5. **main.py** - Pipeline Orchestration
Complete end-to-end pipeline with 4 steps:
1. Data preprocessing
2. Model training
3. Music generation
4. Results analysis

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# For audio synthesis (optional but recommended)
apt-get install fluidsynth
```

### Running the Full Pipeline

```bash
# Run complete pipeline
python main.py

# Or run quick demo (faster)
python main.py --quick
```

### Step-by-Step Usage

#### 1. Preprocess MIDI Data
```python
from preprocessor import MIDIPreprocessor

preprocessor = MIDIPreprocessor('midi_data')
notes = preprocessor.preprocess_all_midi_files()
preprocessor.create_note_mappings()
X, y = preprocessor.create_training_sequences(sequence_length=64)
preprocessor.save_preprocessing_data(X, y)
```

#### 2. Train the Model
```python
from model import MusicGenerationModel
import pickle

# Load preprocessed data
with open('preprocessing_data.pkl', 'rb') as f:
    data = pickle.load(f)

X, y = data['X'], data['y']
n_unique_notes = len(data['note_to_int'])

# Create and train model
model = MusicGenerationModel(n_unique_notes, sequence_length=64)
history = model.train(X, y, epochs=50, batch_size=64)
```

#### 3. Generate Music
```python
from generator import MusicSequenceGenerator

generator = MusicSequenceGenerator('music_model.keras', 'preprocessing_data.pkl')

# Generate with different temperatures
generator.generate_and_save_music('conservative.mid', length=200, temperature=0.5)
generator.generate_and_save_music('balanced.mid', length=200, temperature=0.8)
generator.generate_and_save_music('creative.mid', length=200, temperature=1.2)
```

#### 4. Analyze Results
```python
from utils import AudioProcessor, MusicStatistics

# Analyze generated MIDI
analysis = AudioProcessor.analyze_midi('generated_music.mid')
print(f"Total notes: {analysis['total_notes']}")
print(f"Duration: {analysis['duration_quarters']} quarters")

# Extract metadata
metadata = AudioProcessor.extract_midi_metadata('generated_music.mid')
```

## 📊 Configuration

Customize the pipeline in `main.py`:

```python
config = {
    'midi_folder': 'midi_data',           # MIDI input folder
    'sequence_length': 64,                 # Sequence length for training
    'lstm_units': 256,                     # LSTM unit count
    'dropout_rate': 0.2,                   # Dropout percentage
    'epochs': 50,                          # Training epochs
    'batch_size': 64,                      # Batch size
    'generation_length': 150,              # Notes to generate
    'temperatures': [0.5, 0.8, 1.2]       # Temperature values
}
```

## 🎹 Understanding Temperature

Temperature controls randomness in generation:
- **0.5 (Conservative)**: Deterministic, repeats learned patterns
- **0.8 (Balanced)**: Good mix of learned patterns and variation
- **1.2 (Creative)**: More variation and surprises
- **1.5+ (Experimental)**: Very random, unpredictable

## 📝 Model Details

### Input/Output
- **Input**: 64-note sequences (normalized by unique note count)
- **Output**: Probability distribution over next note
- **Sampling**: Weighted random sampling based on temperature

### Training
- **Loss**: Sparse Categorical Crossentropy
- **Optimizer**: Adam (learning rate: 0.001)
- **Validation Split**: 20%
- **Early Stopping**: After 5 epochs without improvement

### Preprocessing
- Extracts notes, chords, and rests from MIDI
- Maps each unique note to an integer
- Creates overlapping sequences with 64-note window
- Normalizes input values (0-1 range)

## 📁 Project Structure

```
music_generation/
├── main.py                      # Main orchestration script
├── preprocessor.py              # MIDI preprocessing
├── model.py                     # Neural network model
├── generator.py                 # Music generation engine
├── utils.py                     # Audio utilities
├── requirements.txt             # Python dependencies
├── midi_data/                   # Input MIDI files
│   ├── sample_1.mid
│   └── sample_2.mid
└── music_generation_TIMESTAMP/  # Output directory
    ├── config.json
    ├── preprocessing_data.pkl
    ├── music_model.keras
    ├── music_model_history.json
    ├── generated_conservative.mid
    ├── generated_balanced.mid
    ├── generated_creative.mid
    └── generation_analysis.json
```

## 🔧 Advanced Usage

### Using Pre-trained Model
```python
from generator import MusicSequenceGenerator

# Load existing model
generator = MusicSequenceGenerator('my_model.keras', 'preprocessing_data.pkl')

# Generate music
generator.generate_and_save_music('output.mid', length=300, temperature=0.9)
```

### Batch Processing MIDI Files
```python
from utils import batch_process_midi_files

results = batch_process_midi_files('input_midi/', 'output_data/', operation='analyze')
```

### Generating Music Variations
```python
# Generate multiple variations of a melody
base_sequence = generator.generate_sequence(length=100)
variations = generator.generate_variations(base_sequence, num_variations=5)
```

### Merging Generated Pieces
```python
from utils import AudioProcessor

files = ['generated_1.mid', 'generated_2.mid', 'generated_3.mid']
AudioProcessor.merge_midi_files(files, 'merged_composition.mid')
```

## 🎯 Tips for Better Results

1. **More Data**: Train on larger, more diverse MIDI datasets
2. **Longer Training**: Increase epochs for better pattern learning
3. **Sequence Length**: Experiment with different sequence lengths (32, 64, 128)
4. **Model Depth**: Add more LSTM layers for complex patterns
5. **Data Quality**: Use well-formed MIDI files without errors
6. **Preprocessing**: Remove silence and rest-heavy sections
7. **Temperature Tuning**: Find the right balance for your style

## 📈 Expected Results

- **Conservative (0.5)**: Repetitive, but musically sound
- **Balanced (0.8)**: Original while maintaining learned patterns
- **Creative (1.2)**: Novel combinations, sometimes jarring
- **Experimental (1.5+)**: Highly unpredictable, abstract

## 🐛 Troubleshooting

### Out of Memory
- Reduce batch size
- Reduce sequence length
- Use fewer LSTM units

### Poor Generation Quality
- Use more training data
- Increase training epochs
- Adjust sequence length
- Ensure MIDI data quality

### MIDI Conversion Errors
- Validate MIDI files with music21
- Check for corrupted MIDI files
- Ensure proper note naming (C4, D#5, etc.)

## 📚 Dependencies

- **TensorFlow/Keras**: Deep learning framework
- **music21**: MIDI processing and analysis
- **NumPy/Pandas**: Data processing
- **mido**: MIDI file handling
- **pretty_midi**: Advanced MIDI operations

## 🎓 Learning Resources

- Music21 Documentation: http://web.mit.edu/music21/
- LSTM Explained: https://colah.github.io/posts/2015-08-Understanding-LSTMs/
- MIDI Format Guide: https://en.wikipedia.org/wiki/MIDI

## 📄 License

This project is open source and available for educational and research purposes.

## 🤝 Contributing

Feel free to:
- Add more preprocessing techniques
- Implement GAN-based generation
- Add more sophisticated model architectures
- Improve audio synthesis
- Create visualization tools

---

**Created**: 2024
**Last Updated**: 2026
**Status**: Active Development
