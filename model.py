"""
Music Generation Model
LSTM-based neural network for learning and generating music patterns
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import pickle
import json

class MusicGenerationModel:
    def __init__(self, n_unique_notes, sequence_length=64):
        self.n_unique_notes = n_unique_notes
        self.sequence_length = sequence_length
        self.model = None
        
    def build_lstm_model(self, lstm_units=256, dropout_rate=0.2):
        """Build LSTM model for music generation"""
        model = Sequential([
            Input(shape=(self.sequence_length, 1)),
            LSTM(lstm_units, activation='relu', return_sequences=True),
            Dropout(dropout_rate),
            LSTM(lstm_units, activation='relu', return_sequences=True),
            Dropout(dropout_rate),
            LSTM(lstm_units, activation='relu'),
            Dropout(dropout_rate),
            Dense(256, activation='relu'),
            Dropout(dropout_rate),
            Dense(self.n_unique_notes, activation='softmax')
        ])
        
        model.compile(
            loss='sparse_categorical_crossentropy',
            optimizer=Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        print("LSTM Model built successfully")
        print(model.summary())
        return model
    
    def build_bidirectional_model(self, lstm_units=128):
        """Build bidirectional LSTM model"""
        from tensorflow.keras.layers import Bidirectional
        
        model = Sequential([
            Input(shape=(self.sequence_length, 1)),
            Bidirectional(LSTM(lstm_units, activation='relu', return_sequences=True)),
            Dropout(0.2),
            Bidirectional(LSTM(lstm_units, activation='relu')),
            Dropout(0.2),
            Dense(256, activation='relu'),
            Dropout(0.2),
            Dense(self.n_unique_notes, activation='softmax')
        ])
        
        model.compile(
            loss='sparse_categorical_crossentropy',
            optimizer=Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        print("Bidirectional LSTM Model built successfully")
        return model
    
    def prepare_data(self, X, y, test_split=0.2):
        """Prepare data for training"""
        # Reshape X for LSTM (samples, sequence_length, features)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        # Split data
        split_idx = int(len(X) * (1 - test_split))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        return (X_train, X_test), (y_train, y_test)
    
    def train(self, X, y, epochs=50, batch_size=64, model_name='music_model',
               lstm_units=128, dropout_rate=0.3):
        """Train the model"""
        self.model = self.build_lstm_model(lstm_units=lstm_units, dropout_rate=dropout_rate)
        
        (X_train, X_test), (y_train, y_test) = self.prepare_data(X, y)
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ModelCheckpoint(f'{model_name}_best.keras', save_best_only=True, monitor='val_loss')
        ]
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        # Save training history
        self.save_training_history(history, model_name)
        
        # Save model
        self.model.save(f'{model_name}.keras')
        
        print(f"Model training complete. Saved to {model_name}.keras")
        return history
    
    def train_advanced(self, X, y, epochs=50, batch_size=32):
        """Train with bidirectional LSTM and more advanced architecture"""
        self.model = self.build_bidirectional_model()
        
        (X_train, X_test), (y_train, y_test) = self.prepare_data(X, y)
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ModelCheckpoint('music_model_advanced.keras', save_best_only=True)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        self.save_training_history(history, 'music_model_advanced')
        self.model.save('music_model_advanced.keras')
        
        print("Advanced model training complete")
        return history
    
    def save_training_history(self, history, model_name):
        """Save training history as JSON"""
        history_data = {
            'loss': [float(x) for x in history.history['loss']],
            'accuracy': [float(x) for x in history.history['accuracy']],
            'val_loss': [float(x) for x in history.history['val_loss']],
            'val_accuracy': [float(x) for x in history.history['val_accuracy']]
        }
        
        with open(f'{model_name}_history.json', 'w') as f:
            json.dump(history_data, f)
        
        print(f"Training history saved to {model_name}_history.json")
    
    def load_model(self, model_path):
        """Load a pre-trained model"""
        self.model = keras.models.load_model(model_path)
        print(f"Model loaded from {model_path}")
        return self.model
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test data"""
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
        loss, accuracy = self.model.evaluate(X_test, y_test)
        print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")
        return loss, accuracy


if __name__ == "__main__":
    # Example usage
    # Load preprocessing data
    with open('preprocessing_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    X, y = data['X'], data['y']
    n_unique_notes = len(data['note_to_int'])
    
    # Create and train model
    model_obj = MusicGenerationModel(n_unique_notes)
    history = model_obj.train(X, y, epochs=50, batch_size=64)
