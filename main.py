"""
AI Music Generation - Complete Pipeline
Main script that orchestrates the entire music generation workflow
"""

import os
import sys
import json
from datetime import datetime
from preprocessor import MIDIPreprocessor
from model import MusicGenerationModel
from generator import MusicSequenceGenerator
from utils import AudioProcessor, MusicStatistics

class MusicGenerationPipeline:
    def __init__(self, config=None):
        self.config = config or self.default_config()
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"music_generation_{self.timestamp}"
        os.makedirs(self.output_dir, exist_ok=True)
        
    @staticmethod
    def default_config():
        return {
            'midi_folder': 'midi_data',
            'sequence_length': 32,
            'lstm_units': 128,
            'dropout_rate': 0.3,
            'epochs': 80,
            'batch_size': 64,
            'generation_length': 200,
            'temperatures': [0.5, 0.8, 1.2]
        }
    
    def save_config(self):
        """Save pipeline configuration"""
        config_path = os.path.join(self.output_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
        print(f"Configuration saved to {config_path}")
    
    def step1_preprocess_data(self, force_create_samples=False):
        """Step 1: Preprocess MIDI data"""
        print("\n" + "="*60)
        print("STEP 1: PREPROCESSING MIDI DATA")
        print("="*60)
        
        preprocessor = MIDIPreprocessor(self.config['midi_folder'])
        
        # Create sample data if needed
        if force_create_samples or not os.path.exists(self.config['midi_folder']):
            print("Creating sample MIDI files...")
            preprocessor.create_sample_midi_data()
        
        # Preprocess all MIDI files
        print("\nExtracting notes from MIDI files...")
        notes = preprocessor.preprocess_all_midi_files()
        
        if not notes:
            print("ERROR: No notes extracted!")
            return None
        
        # Create mappings
        print("\nCreating note mappings...")
        preprocessor.create_note_mappings()
        
        # Create sequences
        print("\nCreating training sequences...")
        X, y = preprocessor.create_training_sequences(
            sequence_length=self.config['sequence_length']
        )
        
        # Save data
        data_path = os.path.join(self.output_dir, 'preprocessing_data.pkl')
        preprocessor.save_preprocessing_data(X, y, data_path)
        
        # Save statistics
        stats = {
            'total_notes': len(notes),
            'unique_notes': len(preprocessor.note_to_int),
            'training_samples': len(X),
            'sequence_length': self.config['sequence_length']
        }
        
        stats_path = os.path.join(self.output_dir, 'preprocessing_stats.json')
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"\nPreprocessing complete!")
        print(f"Saved data to {data_path}")
        print(f"Saved stats to {stats_path}")
        
        return X, y, preprocessor
    
    def step2_train_model(self, X, y, n_unique_notes):
        """Step 2: Train the model"""
        print("\n" + "="*60)
        print("STEP 2: TRAINING MUSIC GENERATION MODEL")
        print("="*60)
        
        print(f"\nNumber of unique notes: {n_unique_notes}")
        
        model_obj = MusicGenerationModel(
            n_unique_notes,
            self.config['sequence_length']
        )
        
        print(f"\nBuilding LSTM model with {self.config['lstm_units']} units...")
        history = model_obj.train(
            X, y,
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            model_name=os.path.join(self.output_dir, 'music_model'),
            lstm_units=self.config['lstm_units'],
            dropout_rate=self.config['dropout_rate']
        )
        
        print(f"\nModel training complete!")
        return model_obj, history
    
    def step3_generate_music(self, preprocessing_data_path):
        """Step 3: Generate new music"""
        print("\n" + "="*60)
        print("STEP 3: GENERATING NEW MUSIC")
        print("="*60)
        
        model_path = os.path.join(self.output_dir, 'music_model.keras')
        
        if not os.path.exists(model_path):
            print(f"ERROR: Model not found at {model_path}")
            return
        
        generator = MusicSequenceGenerator(model_path, preprocessing_data_path)
        
        # Generate music with different temperatures
        print("\nGenerating music with different styles...")
        
        generated_files = []
        for i, temp in enumerate(self.config['temperatures']):
            style_name = ['conservative', 'balanced', 'creative'][i] if i < 3 else f'style_{i}'
            filename = os.path.join(self.output_dir, f'generated_{style_name}.mid')
            
            print(f"\nGenerating {style_name} music (temperature={temp})...")
            output_path, sequence = generator.generate_and_save_music(
                filename,
                length=self.config['generation_length'],
                temperature=temp
            )
            generated_files.append(output_path)
        
        print(f"\nGenerated {len(generated_files)} music files!")
        return generated_files
    
    def step4_analyze_results(self, generated_files):
        """Step 4: Analyze generated music"""
        print("\n" + "="*60)
        print("STEP 4: ANALYZING GENERATED MUSIC")
        print("="*60)
        
        analysis_results = {}
        
        for midi_file in generated_files:
            print(f"\nAnalyzing {os.path.basename(midi_file)}...")
            
            analysis = AudioProcessor.analyze_midi(midi_file)
            analysis_results[os.path.basename(midi_file)] = analysis
        
        # Save analysis
        analysis_path = os.path.join(self.output_dir, 'generation_analysis.json')
        with open(analysis_path, 'w') as f:
            json.dump(analysis_results, f, indent=2, default=str)
        
        print(f"\nAnalysis saved to {analysis_path}")
        return analysis_results
    
    def run_full_pipeline(self):
        """Run complete pipeline"""
        print("\n" + "="*70)
        print(" " * 15 + "AI MUSIC GENERATION PIPELINE")
        print("="*70)
        
        # Save configuration
        self.save_config()
        
        # Step 1: Preprocess
        result = self.step1_preprocess_data()
        if result is None:
            print("Pipeline failed at preprocessing step")
            return
        
        X, y, preprocessor = result
        
        # Step 2: Train
        n_unique_notes = len(preprocessor.note_to_int)
        model_obj, history = self.step2_train_model(X, y, n_unique_notes)
        
        # Step 3: Generate
        preprocessing_data_path = os.path.join(self.output_dir, 'preprocessing_data.pkl')
        generated_files = self.step3_generate_music(preprocessing_data_path)
        
        # Step 4: Analyze
        if generated_files:
            analysis = self.step4_analyze_results(generated_files)
        
        # Summary
        self.print_summary()
    
    def print_summary(self):
        """Print pipeline summary"""
        print("\n" + "="*70)
        print(" " * 20 + "PIPELINE SUMMARY")
        print("="*70)
        
        print(f"\nOutput Directory: {self.output_dir}/")
        print("\nGenerated Files:")
        
        for file in os.listdir(self.output_dir):
            file_path = os.path.join(self.output_dir, file)
            size = os.path.getsize(file_path)
            print(f"  - {file} ({size} bytes)")
        
        print("\nNext Steps:")
        print("  1. Listen to generated MIDI files")
        print("  2. Fine-tune model parameters if needed")
        print("  3. Train on more diverse MIDI data for better results")
        print("  4. Use generated melodies as inspiration for your music")
        
        print("\n" + "="*70)


# Import numpy for the pipeline
import numpy as np


def quick_demo():
    """Run quick demo without full training"""
    print("Running Quick Demo...")
    
    pipeline = MusicGenerationPipeline()
    pipeline.config['epochs'] = 3  # Very short training
    pipeline.config['generation_length'] = 100
    
    # Preprocess
    result = pipeline.step1_preprocess_data(force_create_samples=True)
    if result:
        X, y, preprocessor = result
        
        # Train (very brief)
        print("\nTraining for 3 epochs (demo mode)...")
        n_unique_notes = len(preprocessor.note_to_int)
        model_obj, history = pipeline.step2_train_model(X, y, n_unique_notes)
        
        # Generate
        preprocessing_data_path = os.path.join(pipeline.output_dir, 'preprocessing_data.pkl')
        generated_files = pipeline.step3_generate_music(preprocessing_data_path)
        
        pipeline.print_summary()


if __name__ == "__main__":
    # Choose mode
    if len(sys.argv) > 1 and sys.argv[1] == '--quick':
        quick_demo()
    else:
        # Run full pipeline
        pipeline = MusicGenerationPipeline()
        pipeline.run_full_pipeline()
