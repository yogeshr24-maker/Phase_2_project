"""train_models.py

Machine learning models for detecting electronic warfare attacks using radar dataset.
Compares quantum-inspired features vs classical radar features.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import warnings

warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


class RadarAttackDetectionTrainer:
    """Trainer for EW attack detection models."""
    
    def __init__(self, dataset_path):
        """Initialize trainer with dataset."""
        self.dataset_path = dataset_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        
    def load_dataset(self):
        """Load radar dataset from CSV."""
        print("=" * 70)
        print("LOADING DATASET")
        print("=" * 70)
        self.df = pd.read_csv(self.dataset_path)
        print(f"Dataset shape: {self.df.shape}")
        print(f"Class distribution:\n{self.df['label'].value_counts().sort_index()}\n")
        
    def define_feature_sets(self):
        """Define classical and quantum-inspired feature sets."""
        # Classical radar features (signal processing basics)
        self.classical_features = [
            'mean_amplitude',
            'std_amplitude',
            'peak_delay_s',
            'snr_est_db'
        ]
        
        # Quantum-inspired features (advanced signal analysis)
        self.quantum_features = [
            'fft_variance',
            'spectral_entropy',
            'max_cross_corr'
        ]
        
        # All features
        self.all_features = self.classical_features + self.quantum_features
        
        print("Feature Sets Defined:")
        print(f"  Classical features ({len(self.classical_features)}): {self.classical_features}")
        print(f"  Quantum-inspired features ({len(self.quantum_features)}): {self.quantum_features}")
        print(f"  Total features ({len(self.all_features)}): {self.all_features}\n")
    
    def split_dataset(self, test_size=0.2, validation_size=0.1):
        """Split dataset into train/validation/test."""
        print("=" * 70)
        print("SPLITTING DATASET")
        print("=" * 70)
        
        X = self.df[self.all_features].values
        y = self.df['label'].values
        
        # First split: train+validation vs test
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
        )
        
        # Second split: train vs validation
        val_ratio = validation_size / (1 - test_size)
        self.X_train, _, self.y_train, _ = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=RANDOM_SEED, stratify=y_temp
        )
        
        print(f"Training set size: {self.X_train.shape[0]} samples")
        print(f"Test set size: {self.X_test.shape[0]} samples")
        print(f"Training label distribution: {np.bincount(self.y_train)}")
        print(f"Test label distribution: {np.bincount(self.y_test)}\n")
        
        # Normalize features
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
    def get_feature_subset(self, feature_names):
        """Extract subset of features by name."""
        feature_indices = [self.all_features.index(f) for f in feature_names]
        X_train_subset = self.X_train[:, feature_indices]
        X_test_subset = self.X_test[:, feature_indices]
        return X_train_subset, X_test_subset
    
    def train_svm(self, X_train, X_test, model_name="SVM (RBF)"):
        """Train SVM with RBF kernel."""
        print(f"Training {model_name}...")
        model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=RANDOM_SEED)
        model.fit(X_train, self.y_train)
        y_pred = model.predict(X_test)
        return model, y_pred
    
    def train_random_forest(self, X_train, X_test, model_name="Random Forest"):
        """Train Random Forest classifier."""
        print(f"Training {model_name}...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
        model.fit(X_train, self.y_train)
        y_pred = model.predict(X_test)
        return model, y_pred
    
    def evaluate_model(self, y_pred, model_name):
        """Evaluate model performance."""
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
        
        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        return accuracy, precision, recall, f1
    
    def train_all_models(self):
        """Train all models and compare."""
        print("=" * 70)
        print("TRAINING QUANTUM-ENHANCED MODELS (All Features)")
        print("=" * 70)
        
        X_train_full, X_test_full = self.X_train, self.X_test
        
        # SVM with all features
        svm_model, svm_pred = self.train_svm(X_train_full, X_test_full, "SVM (RBF) - Quantum-Enhanced")
        accuracy, precision, recall, f1 = self.evaluate_model(svm_pred, "SVM (RBF) - Quantum-Enhanced")
        self.models["SVM (RBF) - Quantum-Enhanced"] = svm_model
        
        # Random Forest with all features
        rf_model, rf_pred = self.train_random_forest(X_train_full, X_test_full, "Random Forest - Quantum-Enhanced")
        accuracy, precision, recall, f1 = self.evaluate_model(rf_pred, "Random Forest - Quantum-Enhanced")
        self.models["Random Forest - Quantum-Enhanced"] = rf_model
        
        print("\n" + "=" * 70)
        print("TRAINING BASELINE MODELS (Classical Features Only)")
        print("=" * 70)
        
        X_train_classical, X_test_classical = self.get_feature_subset(self.classical_features)
        
        # SVM with classical features
        svm_baseline, svm_baseline_pred = self.train_svm(X_train_classical, X_test_classical, "SVM (RBF) - Baseline")
        accuracy, precision, recall, f1 = self.evaluate_model(svm_baseline_pred, "SVM (RBF) - Baseline")
        self.models["SVM (RBF) - Baseline"] = svm_baseline
        
        # Random Forest with classical features
        rf_baseline, rf_baseline_pred = self.train_random_forest(X_train_classical, X_test_classical, "Random Forest - Baseline")
        accuracy, precision, recall, f1 = self.evaluate_model(rf_baseline_pred, "Random Forest - Baseline")
        self.models["Random Forest - Baseline"] = rf_baseline
    
    def print_detailed_report(self):
        """Print detailed classification reports."""
        print("\n" + "=" * 70)
        print("DETAILED CLASSIFICATION REPORTS")
        print("=" * 70)
        
        # Get predictions for detailed reports
        X_train_full, X_test_full = self.X_train, self.X_test
        
        # Quantum-enhanced models
        svm_quantum = self.models["SVM (RBF) - Quantum-Enhanced"]
        svm_quantum_pred = svm_quantum.predict(X_test_full)
        
        print("\nSVM (RBF) - Quantum-Enhanced:")
        print(classification_report(self.y_test, svm_quantum_pred, digits=4))
        
        rf_quantum = self.models["Random Forest - Quantum-Enhanced"]
        rf_quantum_pred = rf_quantum.predict(X_test_full)
        
        print("\nRandom Forest - Quantum-Enhanced:")
        print(classification_report(self.y_test, rf_quantum_pred, digits=4))
        
        # Baseline models
        X_train_classical, X_test_classical = self.get_feature_subset(self.classical_features)
        
        svm_baseline = self.models["SVM (RBF) - Baseline"]
        svm_baseline_pred = svm_baseline.predict(X_test_classical)
        
        print("\nSVM (RBF) - Baseline (Classical Features):")
        print(classification_report(self.y_test, svm_baseline_pred, digits=4))
        
        rf_baseline = self.models["Random Forest - Baseline"]
        rf_baseline_pred = rf_baseline.predict(X_test_classical)
        
        print("\nRandom Forest - Baseline (Classical Features):")
        print(classification_report(self.y_test, rf_baseline_pred, digits=4))
    
    def print_summary(self):
        """Print performance summary and comparison."""
        print("\n" + "=" * 70)
        print("PERFORMANCE SUMMARY")
        print("=" * 70)
        
        # Create summary table
        summary_data = []
        for model_name, metrics in self.results.items():
            summary_data.append({
                'Model': model_name,
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1']:.4f}"
            })
        
        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))
        
        print("\n" + "=" * 70)
        print("QUANTUM-ENHANCED VS BASELINE COMPARISON")
        print("=" * 70)
        
        quantum_svm = self.results["SVM (RBF) - Quantum-Enhanced"]['accuracy']
        baseline_svm = self.results["SVM (RBF) - Baseline"]['accuracy']
        svm_improvement = (quantum_svm - baseline_svm) / baseline_svm * 100
        
        quantum_rf = self.results["Random Forest - Quantum-Enhanced"]['accuracy']
        baseline_rf = self.results["Random Forest - Baseline"]['accuracy']
        rf_improvement = (quantum_rf - baseline_rf) / baseline_rf * 100
        
        print(f"\nSVM (RBF):")
        print(f"  Quantum-Enhanced Accuracy: {quantum_svm:.4f}")
        print(f"  Baseline Accuracy:         {baseline_svm:.4f}")
        print(f"  Improvement:               {svm_improvement:+.2f}%")
        
        print(f"\nRandom Forest:")
        print(f"  Quantum-Enhanced Accuracy: {quantum_rf:.4f}")
        print(f"  Baseline Accuracy:         {baseline_rf:.4f}")
        print(f"  Improvement:               {rf_improvement:+.2f}%")
        
        print(f"\nBest Performing Model: {max(self.results.items(), key=lambda x: x[1]['accuracy'])[0]}")
        print(f"Best Accuracy: {max(self.results.items(), key=lambda x: x[1]['accuracy'])[1]['accuracy']:.4f}")
        print("\n")


def main():
    """Main entry point."""
    # Initialize trainer
    trainer = RadarAttackDetectionTrainer('radar_dataset_2000_each.csv')
    
    # Load and prepare data
    trainer.load_dataset()
    trainer.define_feature_sets()
    trainer.split_dataset(test_size=0.2)
    
    # Train and evaluate models
    trainer.train_all_models()
    
    # Print reports
    trainer.print_detailed_report()
    trainer.print_summary()


if __name__ == "__main__":
    main()
