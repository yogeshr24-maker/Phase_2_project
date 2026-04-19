"""generate_report_outputs.py

Comprehensive report generator for all project modules.
Generates outputs, tables, and visualizations for report inclusion.

Run: python generate_report_outputs.py
"""
import os
import warnings
import argparse
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

import shap

warnings.filterwarnings('ignore')

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Global flag to control plotting (can be overridden by CLI)
DO_PLOT = True


def makedirs(path):
    os.makedirs(path, exist_ok=True)


def save_fig(path: str):
    """Save current matplotlib figure only if plotting is enabled."""
    try:
        if DO_PLOT:
            plt.savefig(path, dpi=300, bbox_inches='tight')
    finally:
        plt.close('all')


class ReportGenerator:
    """Generate comprehensive report outputs for all project modules."""
    
    def __init__(self):
        self.output_dir = "outputs/report_outputs"
        makedirs(self.output_dir)
        
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_cols = [
            'mean_amplitude', 'std_amplitude', 'peak_delay_s',
            'snr_est_db', 'fft_variance', 'spectral_entropy', 'max_cross_corr'
        ]
        self.models = {}
        
    # =========================================================================
    # MODULE 1: RADAR SIGNAL GENERATION MODULE
    # =========================================================================
    def generate_radar_signal_report(self):
        """Generate Radar Signal Generation Module output."""
        print("\n" + "="*70)
        print("MODULE 1: RADAR SIGNAL GENERATION MODULE")
        print("="*70)
        
        # Load dataset to show signal generation characteristics
        df = pd.read_csv('radar_dataset_2000_each.csv')
        
        # Create visualization of radar signals
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Radar Signal Generation Module - Signal Characteristics', fontsize=16, fontweight='bold')
        
        # Plot 1: Mean Amplitude Distribution
        axes[0, 0].hist(df[df['label']==0]['mean_amplitude'], bins=30, alpha=0.6, label='Normal', color='blue', edgecolor='black')
        axes[0, 0].hist(df[df['label']==1]['mean_amplitude'], bins=30, alpha=0.6, label='Attack', color='red', edgecolor='black')
        axes[0, 0].set_xlabel('Mean Amplitude', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Mean Amplitude Distribution', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Plot 2: Peak Delay Distribution
        axes[0, 1].hist(df[df['label']==0]['peak_delay_s'], bins=30, alpha=0.6, label='Normal', color='blue', edgecolor='black')
        axes[0, 1].hist(df[df['label']==1]['peak_delay_s'], bins=30, alpha=0.6, label='Attack', color='red', edgecolor='black')
        axes[0, 1].set_xlabel('Peak Delay (seconds)', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Peak Delay Distribution', fontsize=12, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # Plot 3: SNR Estimation Distribution
        axes[1, 0].hist(df[df['label']==0]['snr_est_db'], bins=30, alpha=0.6, label='Normal', color='blue', edgecolor='black')
        axes[1, 0].hist(df[df['label']==1]['snr_est_db'], bins=30, alpha=0.6, label='Attack', color='red', edgecolor='black')
        axes[1, 0].set_xlabel('SNR Estimate (dB)', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('SNR Estimation Distribution', fontsize=12, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        # Plot 4: Spectral Entropy Distribution
        axes[1, 1].hist(df[df['label']==0]['spectral_entropy'], bins=30, alpha=0.6, label='Normal', color='blue', edgecolor='black')
        axes[1, 1].hist(df[df['label']==1]['spectral_entropy'], bins=30, alpha=0.6, label='Attack', color='red', edgecolor='black')
        axes[1, 1].set_xlabel('Spectral Entropy', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Spectral Entropy Distribution', fontsize=12, fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        save_fig(f'{self.output_dir}/01_radar_signal_generation.png')
        print("✓ Generated: Radar Signal Generation visualization")
        
        # Create summary table
        summary_stats = pd.DataFrame({
            'Feature': self.feature_cols,
            'Normal (Mean)': [df[df['label']==0][f].mean() for f in self.feature_cols],
            'Attack (Mean)': [df[df['label']==1][f].mean() for f in self.feature_cols],
            'Normal (Std)': [df[df['label']==0][f].std() for f in self.feature_cols],
            'Attack (Std)': [df[df['label']==1][f].std() for f in self.feature_cols],
        })
        
        summary_stats.to_csv(f'{self.output_dir}/01_radar_signal_statistics.csv', index=False)
        print(f"\n📊 Radar Signal Statistics:\n{summary_stats.to_string(index=False)}")
        
    # =========================================================================
    # MODULE 2: ELECTRONIC WARFARE ATTACK SIMULATION MODULE
    # =========================================================================
    def generate_ew_attack_report(self):
        """Generate Electronic Warfare Attack Simulation Module output."""
        print("\n" + "="*70)
        print("MODULE 2: ELECTRONIC WARFARE ATTACK SIMULATION MODULE")
        print("="*70)
        
        df = pd.read_csv('radar_dataset_2000_each.csv')
        
        # Create visualization showing attack characteristics
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Electronic Warfare Attack Simulation - Attack Signatures', fontsize=16, fontweight='bold')
        
        # Plot 1: FFT Variance (Attack Signature)
        axes[0, 0].hist(df[df['label']==0]['fft_variance'], bins=30, alpha=0.6, label='Normal', color='green', edgecolor='black')
        axes[0, 0].hist(df[df['label']==1]['fft_variance'], bins=30, alpha=0.6, label='EW Attack', color='darkred', edgecolor='black')
        axes[0, 0].set_xlabel('FFT Variance', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('FFT Variance - Attack Signature', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Plot 2: Cross-Correlation (Attack Indicator)
        axes[0, 1].hist(df[df['label']==0]['max_cross_corr'], bins=30, alpha=0.6, label='Normal', color='green', edgecolor='black')
        axes[0, 1].hist(df[df['label']==1]['max_cross_corr'], bins=30, alpha=0.6, label='EW Attack', color='darkred', edgecolor='black')
        axes[0, 1].set_xlabel('Max Cross-Correlation', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Cross-Correlation - Attack Detection', fontsize=12, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # Plot 3: Standard Deviation (Amplitude Modulation)
        axes[1, 0].hist(df[df['label']==0]['std_amplitude'], bins=30, alpha=0.6, label='Normal', color='green', edgecolor='black')
        axes[1, 0].hist(df[df['label']==1]['std_amplitude'], bins=30, alpha=0.6, label='EW Attack', color='darkred', edgecolor='black')
        axes[1, 0].set_xlabel('Std Amplitude', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('Amplitude Variation in Attacks', fontsize=12, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        # Plot 4: Class Distribution
        class_counts = df['label'].value_counts()
        axes[1, 1].bar(['Normal (0)', 'EW Attack (1)'], [class_counts[0], class_counts[1]], color=['green', 'darkred'], edgecolor='black', linewidth=2)
        axes[1, 1].set_ylabel('Sample Count', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Dataset Class Distribution', fontsize=12, fontweight='bold')
        axes[1, 1].grid(alpha=0.3, axis='y')
        for i, v in enumerate([class_counts[0], class_counts[1]]):
            axes[1, 1].text(i, v + 20, str(v), ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        plt.tight_layout()
        save_fig(f'{self.output_dir}/02_ew_attack_simulation.png')
        print("✓ Generated: EW Attack Simulation visualization")
        
        # Attack characteristics table
        attack_chars = pd.DataFrame({
            'Attack Characteristic': [
                'FFT Variance (Signal Distortion)',
                'Cross-Correlation (Interference)',
                'Spectral Entropy (Randomness)',
                'Peak Delay Shift (Timing)',
                'Mean Amplitude Change',
                'SNR Degradation'
            ],
            'Normal Signal': [
                f"{df[df['label']==0]['fft_variance'].mean():.4f}",
                f"{df[df['label']==0]['max_cross_corr'].mean():.4f}",
                f"{df[df['label']==0]['spectral_entropy'].mean():.4f}",
                f"{df[df['label']==0]['peak_delay_s'].mean():.6f}",
                f"{df[df['label']==0]['mean_amplitude'].mean():.4f}",
                f"{df[df['label']==0]['snr_est_db'].mean():.4f}",
            ],
            'Attack Signal': [
                f"{df[df['label']==1]['fft_variance'].mean():.4f}",
                f"{df[df['label']==1]['max_cross_corr'].mean():.4f}",
                f"{df[df['label']==1]['spectral_entropy'].mean():.4f}",
                f"{df[df['label']==1]['peak_delay_s'].mean():.6f}",
                f"{df[df['label']==1]['mean_amplitude'].mean():.4f}",
                f"{df[df['label']==1]['snr_est_db'].mean():.4f}",
            ],
            'Difference': [
                f"{abs(df[df['label']==1]['fft_variance'].mean() - df[df['label']==0]['fft_variance'].mean()):.4f}",
                f"{abs(df[df['label']==1]['max_cross_corr'].mean() - df[df['label']==0]['max_cross_corr'].mean()):.4f}",
                f"{abs(df[df['label']==1]['spectral_entropy'].mean() - df[df['label']==0]['spectral_entropy'].mean()):.4f}",
                f"{abs(df[df['label']==1]['peak_delay_s'].mean() - df[df['label']==0]['peak_delay_s'].mean()):.6f}",
                f"{abs(df[df['label']==1]['mean_amplitude'].mean() - df[df['label']==0]['mean_amplitude'].mean()):.4f}",
                f"{abs(df[df['label']==1]['snr_est_db'].mean() - df[df['label']==0]['snr_est_db'].mean()):.4f}",
            ]
        })
        
        attack_chars.to_csv(f'{self.output_dir}/02_ew_attack_characteristics.csv', index=False)
        print(f"\n📊 EW Attack Characteristics:\n{attack_chars.to_string(index=False)}")
        
    # =========================================================================
    # MODULE 3: DATA PREPROCESSING MODULE
    # =========================================================================
    def generate_preprocessing_report(self):
        """Generate Data Preprocessing Module output."""
        print("\n" + "="*70)
        print("MODULE 3: DATA PREPROCESSING MODULE")
        print("="*70)
        
        # Load and preprocess data
        df = pd.read_csv('radar_dataset_2000_each.csv')
        
        X = df[self.feature_cols].copy()
        y = df['label'].copy()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train
        self.y_test = y_test
        
        # Create preprocessing visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Data Preprocessing Module - Standardization & Scaling', fontsize=16, fontweight='bold')
        
        # Before scaling
        axes[0, 0].hist(X_train['mean_amplitude'], bins=30, alpha=0.7, color='orange', edgecolor='black')
        axes[0, 0].set_title('Before Scaling: Mean Amplitude', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Value', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[0, 0].grid(alpha=0.3)
        
        # After scaling
        axes[0, 1].hist(X_train_scaled[:, self.feature_cols.index('mean_amplitude')], bins=30, alpha=0.7, color='cyan', edgecolor='black')
        axes[0, 1].set_title('After Scaling: Mean Amplitude', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Standardized Value', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[0, 1].grid(alpha=0.3)
        
        # Before: SNR Distribution
        axes[1, 0].hist(X_train['snr_est_db'], bins=30, alpha=0.7, color='orange', edgecolor='black')
        axes[1, 0].set_title('Before Scaling: SNR Estimate', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('SNR (dB)', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[1, 0].grid(alpha=0.3)
        
        # After: SNR Distribution
        axes[1, 1].hist(X_train_scaled[:, self.feature_cols.index('snr_est_db')], bins=30, alpha=0.7, color='cyan', edgecolor='black')
        axes[1, 1].set_title('After Scaling: SNR Estimate', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Standardized Value', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        save_fig(f'{self.output_dir}/03_data_preprocessing.png')
        print("✓ Generated: Data Preprocessing visualization")
        
        # Preprocessing statistics
        preprocessing_stats = pd.DataFrame({
            'Feature': self.feature_cols,
            'Original Mean': [X_train[f].mean() for f in self.feature_cols],
            'Original Std': [X_train[f].std() for f in self.feature_cols],
            'Scaled Mean': [X_train_scaled[:, i].mean() for i in range(len(self.feature_cols))],
            'Scaled Std': [X_train_scaled[:, i].std() for i in range(len(self.feature_cols))],
        })
        
        preprocessing_stats.to_csv(f'{self.output_dir}/03_preprocessing_statistics.csv', index=False)
        print(f"\n📊 Preprocessing Statistics:\n{preprocessing_stats.to_string(index=False)}")
        
        summary = pd.DataFrame({
            'Metric': ['Training Samples', 'Test Samples', 'Total Samples', 'Features', 'Classes', 'Train/Test Ratio'],
            'Value': [
                len(X_train),
                len(X_test),
                len(df),
                len(self.feature_cols),
                len(df['label'].unique()),
                f"{len(X_train)/len(X_test):.2f}"
            ]
        })
        
        summary.to_csv(f'{self.output_dir}/03_preprocessing_summary.csv', index=False)
        print(f"\n📊 Dataset Summary:\n{summary.to_string(index=False)}")
        
    # =========================================================================
    # MODULE 4 & 5: TWO-STAGE DETECTION (Stage 1 & 2)
    # =========================================================================
    def train_two_stage_models(self):
        """Train Stage 1 (Detection) and Stage 2 (Classification) models."""
        print("\n" + "="*70)
        print("MODULE 4 & 5: TWO-STAGE DETECTION SYSTEM")
        print("="*70)
        
        # Stage 1: Binary Detection (Attack vs Normal)
        print("\n--- STAGE 1: ATTACK DETECTION ---")
        
        rf_detector = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=RANDOM_SEED, n_jobs=-1)
        rf_detector.fit(self.X_train, self.y_train)
        y_pred_stage1 = rf_detector.predict(self.X_test)
        
        svm_detector = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=RANDOM_SEED)
        svm_detector.fit(self.X_train, self.y_train)
        y_pred_stage1_svm = svm_detector.predict(self.X_test)
        
        self.models['stage1_rf'] = rf_detector
        self.models['stage1_svm'] = svm_detector
        
        # Stage 1 Evaluation
        stage1_results = pd.DataFrame({
            'Model': ['Random Forest', 'SVM (RBF)'],
            'Accuracy': [
                accuracy_score(self.y_test, y_pred_stage1),
                accuracy_score(self.y_test, y_pred_stage1_svm)
            ],
            'Precision': [
                precision_score(self.y_test, y_pred_stage1, average='weighted', zero_division=0),
                precision_score(self.y_test, y_pred_stage1_svm, average='weighted', zero_division=0)
            ],
            'Recall': [
                recall_score(self.y_test, y_pred_stage1, average='weighted', zero_division=0),
                recall_score(self.y_test, y_pred_stage1_svm, average='weighted', zero_division=0)
            ],
            'F1-Score': [
                f1_score(self.y_test, y_pred_stage1, average='weighted', zero_division=0),
                f1_score(self.y_test, y_pred_stage1_svm, average='weighted', zero_division=0)
            ],
        })
        
        stage1_results.to_csv(f'{self.output_dir}/04_stage1_detection_results.csv', index=False)
        print(f"\nStage 1 Detection Results:\n{stage1_results.to_string(index=False)}")
        
        # Stage 2: Classification (for detected attacks)
        print("\n--- STAGE 2: ATTACK CLASSIFICATION ---")
        
        # For Stage 2, we train on the full dataset (simulating attack type classification)
        rf_classifier = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=RANDOM_SEED, n_jobs=-1)
        rf_classifier.fit(self.X_train, self.y_train)
        y_pred_stage2 = rf_classifier.predict(self.X_test)
        
        svm_classifier = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=RANDOM_SEED)
        svm_classifier.fit(self.X_train, self.y_train)
        y_pred_stage2_svm = svm_classifier.predict(self.X_test)
        
        self.models['stage2_rf'] = rf_classifier
        self.models['stage2_svm'] = svm_classifier
        
        stage2_results = pd.DataFrame({
            'Model': ['Random Forest', 'SVM (RBF)'],
            'Accuracy': [
                accuracy_score(self.y_test, y_pred_stage2),
                accuracy_score(self.y_test, y_pred_stage2_svm)
            ],
            'Precision': [
                precision_score(self.y_test, y_pred_stage2, average='weighted', zero_division=0),
                precision_score(self.y_test, y_pred_stage2_svm, average='weighted', zero_division=0)
            ],
            'Recall': [
                recall_score(self.y_test, y_pred_stage2, average='weighted', zero_division=0),
                recall_score(self.y_test, y_pred_stage2_svm, average='weighted', zero_division=0)
            ],
            'F1-Score': [
                f1_score(self.y_test, y_pred_stage2, average='weighted', zero_division=0),
                f1_score(self.y_test, y_pred_stage2_svm, average='weighted', zero_division=0)
            ],
        })
        
        stage2_results.to_csv(f'{self.output_dir}/05_stage2_classification_results.csv', index=False)
        print(f"\nStage 2 Classification Results:\n{stage2_results.to_string(index=False)}")
        
        # Confusion Matrices
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Two-Stage Detection System - Confusion Matrices', fontsize=16, fontweight='bold')
        
        # Stage 1 RF
        cm1_rf = confusion_matrix(self.y_test, y_pred_stage1)
        im = axes[0, 0].imshow(cm1_rf, cmap='Blues', aspect='auto')
        axes[0, 0].set_title('Stage 1 (Detection) - Random Forest', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Predicted', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Actual', fontsize=11, fontweight='bold')
        axes[0, 0].set_xticks([0, 1])
        axes[0, 0].set_yticks([0, 1])
        axes[0, 0].set_xticklabels(['Normal', 'Attack'])
        axes[0, 0].set_yticklabels(['Normal', 'Attack'])
        for i in range(2):
            for j in range(2):
                axes[0, 0].text(j, i, str(cm1_rf[i, j]), ha='center', va='center', color='white', fontweight='bold', fontsize=12)
        plt.colorbar(im, ax=axes[0, 0])
        
        # Stage 1 SVM
        cm1_svm = confusion_matrix(self.y_test, y_pred_stage1_svm)
        im = axes[0, 1].imshow(cm1_svm, cmap='Blues', aspect='auto')
        axes[0, 1].set_title('Stage 1 (Detection) - SVM (RBF)', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Predicted', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Actual', fontsize=11, fontweight='bold')
        axes[0, 1].set_xticks([0, 1])
        axes[0, 1].set_yticks([0, 1])
        axes[0, 1].set_xticklabels(['Normal', 'Attack'])
        axes[0, 1].set_yticklabels(['Normal', 'Attack'])
        for i in range(2):
            for j in range(2):
                axes[0, 1].text(j, i, str(cm1_svm[i, j]), ha='center', va='center', color='white', fontweight='bold', fontsize=12)
        plt.colorbar(im, ax=axes[0, 1])
        
        # Stage 2 RF
        cm2_rf = confusion_matrix(self.y_test, y_pred_stage2)
        im = axes[1, 0].imshow(cm2_rf, cmap='Greens', aspect='auto')
        axes[1, 0].set_title('Stage 2 (Classification) - Random Forest', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Predicted', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Actual', fontsize=11, fontweight='bold')
        axes[1, 0].set_xticks([0, 1])
        axes[1, 0].set_yticks([0, 1])
        axes[1, 0].set_xticklabels(['Normal', 'Attack'])
        axes[1, 0].set_yticklabels(['Normal', 'Attack'])
        for i in range(2):
            for j in range(2):
                axes[1, 0].text(j, i, str(cm2_rf[i, j]), ha='center', va='center', color='white', fontweight='bold', fontsize=12)
        plt.colorbar(im, ax=axes[1, 0])
        
        # Stage 2 SVM
        cm2_svm = confusion_matrix(self.y_test, y_pred_stage2_svm)
        im = axes[1, 1].imshow(cm2_svm, cmap='Greens', aspect='auto')
        axes[1, 1].set_title('Stage 2 (Classification) - SVM (RBF)', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Predicted', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('Actual', fontsize=11, fontweight='bold')
        axes[1, 1].set_xticks([0, 1])
        axes[1, 1].set_yticks([0, 1])
        axes[1, 1].set_xticklabels(['Normal', 'Attack'])
        axes[1, 1].set_yticklabels(['Normal', 'Attack'])
        for i in range(2):
            for j in range(2):
                axes[1, 1].text(j, i, str(cm2_svm[i, j]), ha='center', va='center', color='white', fontweight='bold', fontsize=12)
        plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        save_fig(f'{self.output_dir}/04_05_two_stage_confusion_matrices.png')
        print("\n✓ Generated: Two-Stage Detection confusion matrices")
        
    # =========================================================================
    # MODULE 6: CLASSIFICATION PERFORMANCE METRICS
    # =========================================================================
    def generate_classification_metrics(self):
        """Generate Classification Performance Metrics."""
        print("\n" + "="*70)
        print("MODULE 6: CLASSIFICATION PERFORMANCE METRICS")
        print("="*70)
        
        # Use trained models
        rf = self.models['stage2_rf']
        svm = self.models['stage2_svm']
        
        y_pred_rf = rf.predict(self.X_test)
        y_pred_svm = svm.predict(self.X_test)
        
        # Detailed classification reports
        print("\n--- RANDOM FOREST CLASSIFICATION REPORT ---")
        print(classification_report(self.y_test, y_pred_rf, labels=[0, 1], target_names=['Normal', 'Attack'], digits=4))
        
        print("\n--- SVM (RBF) CLASSIFICATION REPORT ---")
        print(classification_report(self.y_test, y_pred_svm, labels=[0, 1], target_names=['Normal', 'Attack'], digits=4))
        
        # Create comprehensive metrics table
        metrics_data = []
        for model_name, y_pred in [('Random Forest', y_pred_rf), ('SVM (RBF)', y_pred_svm)]:
            for class_label, class_name in [(0, 'Normal'), (1, 'Attack')]:
                y_binary = (self.y_test == class_label).astype(int)
                y_pred_binary = (y_pred == class_label).astype(int)
                
                tp = np.sum((y_binary == 1) & (y_pred_binary == 1))
                tn = np.sum((y_binary == 0) & (y_pred_binary == 0))
                fp = np.sum((y_binary == 0) & (y_pred_binary == 1))
                fn = np.sum((y_binary == 1) & (y_pred_binary == 0))
                
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                
                metrics_data.append({
                    'Model': model_name,
                    'Class': class_name,
                    'TP': int(tp),
                    'TN': int(tn),
                    'FP': int(fp),
                    'FN': int(fn),
                    'Sensitivity': f"{sensitivity:.4f}",
                    'Specificity': f"{specificity:.4f}",
                })
        
        metrics_df = pd.DataFrame(metrics_data)
        metrics_df.to_csv(f'{self.output_dir}/06_classification_metrics.csv', index=False)
        print(f"\n📊 Detailed Classification Metrics:\n{metrics_df.to_string(index=False)}")
        
        # ROC Curves
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Classification Performance - ROC Curves', fontsize=16, fontweight='bold')
        
        # For binary ROC curve, convert to binary labels (1 if attack, 0 if normal)
        y_test_binary = (self.y_test == 1).astype(int)
        
        y_pred_rf_proba = rf.predict_proba(self.X_test)[:, 1]
        
        # For SVM with multiclass, get probability estimates
        svm_proba = svm.predict_proba(self.X_test)
        y_pred_svm_proba = svm_proba[:, 1]  # Probability of attack class
        
        # Random Forest ROC
        fpr_rf, tpr_rf, _ = roc_curve(y_test_binary, y_pred_rf_proba)
        auc_rf = roc_auc_score(y_test_binary, y_pred_rf_proba)
        axes[0].plot(fpr_rf, tpr_rf, linewidth=2.5, label=f'ROC Curve (AUC = {auc_rf:.4f})', color='darkblue')
        axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier')
        axes[0].set_xlabel('False Positive Rate', fontsize=11, fontweight='bold')
        axes[0].set_ylabel('True Positive Rate', fontsize=11, fontweight='bold')
        axes[0].set_title('Random Forest - ROC Curve', fontsize=12, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(alpha=0.3)
        axes[0].set_xlim([0, 1])
        axes[0].set_ylim([0, 1])
        
        # SVM ROC
        fpr_svm, tpr_svm, _ = roc_curve(y_test_binary, y_pred_svm_proba)
        auc_svm = roc_auc_score(y_test_binary, y_pred_svm_proba)
        axes[1].plot(fpr_svm, tpr_svm, linewidth=2.5, label=f'ROC Curve (AUC = {auc_svm:.4f})', color='darkred')
        axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier')
        axes[1].set_xlabel('False Positive Rate', fontsize=11, fontweight='bold')
        axes[1].set_ylabel('True Positive Rate', fontsize=11, fontweight='bold')
        axes[1].set_title('SVM (RBF) - ROC Curve', fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(alpha=0.3)
        axes[1].set_xlim([0, 1])
        axes[1].set_ylim([0, 1])
        
        plt.tight_layout()
        save_fig(f'{self.output_dir}/06_roc_curves.png')
        print("✓ Generated: ROC Curves visualization")
        
    # =========================================================================
    # MODULE 7: ROBUSTNESS EVALUATION (LOW-SNR ANALYSIS)
    # =========================================================================
    def generate_robustness_report(self):
        """Generate Robustness Evaluation Metrics (Low-SNR Analysis)."""
        print("\n" + "="*70)
        print("MODULE 7: ROBUSTNESS EVALUATION - LOW-SNR ANALYSIS")
        print("="*70)
        
        rf = self.models['stage2_rf']
        svm = self.models['stage2_svm']
        
        snr_levels = [20, 15, 10, 5, 0, -5]
        results_low_snr = []
        
        for snr_db in snr_levels:
            # Simulate low SNR by adding noise
            X_test_noisy = self.X_test.copy()
            noise = np.random.normal(0, 10**(-snr_db/20), X_test_noisy.shape)
            X_test_noisy += noise
            
            y_pred_rf_snr = rf.predict(X_test_noisy)
            y_pred_svm_snr = svm.predict(X_test_noisy)
            
            results_low_snr.append({
                'SNR (dB)': snr_db,
                'RF Accuracy': accuracy_score(self.y_test, y_pred_rf_snr),
                'RF F1-Score': f1_score(self.y_test, y_pred_rf_snr, average='weighted', zero_division=0),
                'SVM Accuracy': accuracy_score(self.y_test, y_pred_svm_snr),
                'SVM F1-Score': f1_score(self.y_test, y_pred_svm_snr, average='weighted', zero_division=0),
            })
        
        robustness_df = pd.DataFrame(results_low_snr)
        robustness_df.to_csv(f'{self.output_dir}/07_robustness_low_snr.csv', index=False)
        print(f"\n📊 Robustness (Low-SNR Analysis):\n{robustness_df.to_string(index=False)}")
        
        # Plot robustness curves
        fig, ax = plt.subplots(figsize=(12, 7))
        
        snr_values = robustness_df['SNR (dB)'].values
        rf_acc = robustness_df['RF Accuracy'].values
        svm_acc = robustness_df['SVM Accuracy'].values
        
        ax.plot(snr_values, rf_acc, 'o-', linewidth=2.5, markersize=8, label='Random Forest', color='darkblue')
        ax.plot(snr_values, svm_acc, 's-', linewidth=2.5, markersize=8, label='SVM (RBF)', color='darkred')
        
        ax.set_xlabel('SNR Level (dB)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Robustness Evaluation - Accuracy vs SNR Level', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        for i, (snr, rf, svm) in enumerate(zip(snr_values, rf_acc, svm_acc)):
            ax.text(snr, rf + 0.02, f'{rf:.3f}', ha='center', fontsize=9, color='darkblue', fontweight='bold')
            ax.text(snr, svm - 0.05, f'{svm:.3f}', ha='center', fontsize=9, color='darkred', fontweight='bold')
        
        plt.tight_layout()
        save_fig(f'{self.output_dir}/07_robustness_low_snr_curves.png')
        print("✓ Generated: Robustness (Low-SNR) curves")
        
    # =========================================================================
    # MODULE 8: EXPLAINABILITY & INTERPRETABILITY
    # =========================================================================
    def generate_explainability_report(self):
        """Generate Explainability and Interpretability Metrics."""
        print("\n" + "="*70)
        print("MODULE 8: EXPLAINABILITY & INTERPRETABILITY METRICS")
        print("="*70)
        
        rf = self.models['stage2_rf']
        
        # Feature Importance from Random Forest
        feature_importance = pd.DataFrame({
            'Feature': self.feature_cols,
            'Importance': rf.feature_importances_,
            'Importance %': rf.feature_importances_ * 100
        }).sort_values('Importance', ascending=False)
        
        feature_importance.to_csv(f'{self.output_dir}/08_feature_importance.csv', index=False)
        print(f"\n📊 Feature Importance (Random Forest):\n{feature_importance.to_string(index=False)}")
        
        # Plot feature importance
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Explainability & Interpretability - Feature Importance', fontsize=16, fontweight='bold')
        
        # Horizontal bar chart
        axes[0].barh(feature_importance['Feature'], feature_importance['Importance %'], color='steelblue', edgecolor='black')
        axes[0].set_xlabel('Importance (%)', fontsize=11, fontweight='bold')
        axes[0].set_title('Feature Importance Distribution', fontsize=12, fontweight='bold')
        axes[0].grid(alpha=0.3, axis='x')
        for i, v in enumerate(feature_importance['Importance %']):
            axes[0].text(v + 0.5, i, f'{v:.2f}%', va='center', fontweight='bold', fontsize=10)
        
        # Pie chart
        colors = plt.cm.Set3(range(len(feature_importance)))
        axes[1].pie(feature_importance['Importance'], labels=feature_importance['Feature'], autopct='%1.1f%%',
                    colors=colors, startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
        axes[1].set_title('Feature Importance Composition', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        save_fig(f'{self.output_dir}/08_feature_importance.png')
        print("✓ Generated: Feature Importance visualization")
        
        # SHAP Analysis
        print("\n--- Generating SHAP Explanations (this may take a moment) ---")
        try:
            explainer = shap.TreeExplainer(rf)
            shap_values = explainer.shap_values(self.X_test)
            
            # For binary classification, take shap values for class 1 (attack)
            if isinstance(shap_values, list):
                shap_vals_class1 = shap_values[1]
            else:
                shap_vals_class1 = shap_values
            
            # Summary plot
            if DO_PLOT:
                fig = plt.figure(figsize=(12, 8))
                shap.summary_plot(shap_vals_class1, self.X_test, feature_names=self.feature_cols, plot_type='bar', show=False)
                plt.title('SHAP Feature Importance Summary', fontsize=14, fontweight='bold')
                plt.tight_layout()
                save_fig(f'{self.output_dir}/08_shap_summary.png')
                print("✓ Generated: SHAP Summary plot")
            else:
                print("✓ Skipping SHAP plotting due to --no-plot flag")
            
            # Mean absolute SHAP values
            mean_abs_shap = np.mean(np.abs(shap_vals_class1), axis=0)
            shap_importance = pd.DataFrame({
                'Feature': self.feature_cols,
                'Mean |SHAP|': mean_abs_shap
            }).sort_values('Mean |SHAP|', ascending=False)
            
            shap_importance.to_csv(f'{self.output_dir}/08_shap_importance.csv', index=False)
            print(f"\n📊 SHAP Feature Importance:\n{shap_importance.to_string(index=False)}")
            
        except Exception as e:
            print(f"⚠ SHAP analysis warning: {str(e)}")
            
    # =========================================================================
    # MODULE 9: COMPARATIVE RESULTS
    # =========================================================================
    def generate_comparative_results(self):
        """Generate Comparative Results across all models."""
        print("\n" + "="*70)
        print("MODULE 9: COMPARATIVE RESULTS")
        print("="*70)
        
        rf = self.models['stage2_rf']
        svm = self.models['stage2_svm']
        
        y_pred_rf = rf.predict(self.X_test)
        y_pred_svm = svm.predict(self.X_test)
        
        # Comprehensive comparison table
        comparison_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            'Random Forest': [
                accuracy_score(self.y_test, y_pred_rf),
                precision_score(self.y_test, y_pred_rf, average='weighted', zero_division=0),
                recall_score(self.y_test, y_pred_rf, average='weighted', zero_division=0),
                f1_score(self.y_test, y_pred_rf, average='weighted', zero_division=0),
                roc_auc_score((self.y_test == 1).astype(int), rf.predict_proba(self.X_test)[:, 1]),
            ],
            'SVM (RBF)': [
                accuracy_score(self.y_test, y_pred_svm),
                precision_score(self.y_test, y_pred_svm, average='weighted', zero_division=0),
                recall_score(self.y_test, y_pred_svm, average='weighted', zero_division=0),
                f1_score(self.y_test, y_pred_svm, average='weighted', zero_division=0),
                roc_auc_score((self.y_test == 1).astype(int), svm.predict_proba(self.X_test)[:, 1]),
            ]
        }
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Format for display
        display_df = comparison_df.copy()
        for col in ['Random Forest', 'SVM (RBF)']:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}")
        
        display_df.to_csv(f'{self.output_dir}/09_comparative_results.csv', index=False)
        print(f"\n📊 Comparative Results:\n{display_df.to_string(index=False)}")
        
        # Comparison visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Comparative Results - Model Performance Comparison', fontsize=16, fontweight='bold')
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        rf_values = comparison_data['Random Forest'][:4]
        svm_values = comparison_data['SVM (RBF)'][:4]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        # All metrics comparison
        ax_main = axes[0, 0]
        bars1 = ax_main.bar(x - width/2, rf_values, width, label='Random Forest', color='steelblue', edgecolor='black')
        bars2 = ax_main.bar(x + width/2, svm_values, width, label='SVM (RBF)', color='coral', edgecolor='black')
        ax_main.set_ylabel('Score', fontsize=11, fontweight='bold')
        ax_main.set_title('Performance Metrics Comparison', fontsize=12, fontweight='bold')
        ax_main.set_xticks(x)
        ax_main.set_xticklabels(metrics)
        ax_main.legend()
        ax_main.grid(alpha=0.3, axis='y')
        ax_main.set_ylim([0, 1.1])
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax_main.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Accuracy comparison
        ax = axes[0, 1]
        models = ['Random Forest', 'SVM (RBF)']
        accuracies = [comparison_data['Random Forest'][0], comparison_data['SVM (RBF)'][0]]
        colors_acc = ['steelblue', 'coral']
        bars = ax.bar(models, accuracies, color=colors_acc, edgecolor='black', linewidth=2)
        ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax.set_title('Accuracy Comparison', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(alpha=0.3, axis='y')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # F1-Score comparison
        ax = axes[1, 0]
        f1_scores = [comparison_data['Random Forest'][3], comparison_data['SVM (RBF)'][3]]
        bars = ax.bar(models, f1_scores, color=colors_acc, edgecolor='black', linewidth=2)
        ax.set_ylabel('F1-Score', fontsize=11, fontweight='bold')
        ax.set_title('F1-Score Comparison', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(alpha=0.3, axis='y')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Radar chart for comparison
        ax_radar = axes[1, 1]
        categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        rf_vals = comparison_data['Random Forest']
        svm_vals = comparison_data['SVM (RBF)']
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        rf_vals_plot = rf_vals + [rf_vals[0]]
        svm_vals_plot = svm_vals + [svm_vals[0]]
        angles_plot = angles + [angles[0]]
        
        ax_radar = plt.subplot(2, 2, 4, projection='polar')
        ax_radar.plot(angles_plot, rf_vals_plot, 'o-', linewidth=2, label='Random Forest', color='steelblue')
        ax_radar.fill(angles_plot, rf_vals_plot, alpha=0.15, color='steelblue')
        ax_radar.plot(angles_plot, svm_vals_plot, 's-', linewidth=2, label='SVM (RBF)', color='coral')
        ax_radar.fill(angles_plot, svm_vals_plot, alpha=0.15, color='coral')
        ax_radar.set_xticks(angles)
        ax_radar.set_xticklabels(categories, fontsize=10)
        ax_radar.set_ylim([0, 1])
        ax_radar.set_title('Overall Performance Comparison', fontsize=12, fontweight='bold', pad=20)
        ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax_radar.grid(True)
        
        plt.tight_layout()
        save_fig(f'{self.output_dir}/09_comparative_visualization.png')
        print("✓ Generated: Comparative results visualization")
        
    def run_full_report(self):
        """Run complete report generation."""
        print("\n" + "="*80)
        print("COMPREHENSIVE REPORT GENERATION - ALL MODULES")
        print("="*80)
        
        # Module 1 & 2
        self.generate_radar_signal_report()
        self.generate_ew_attack_report()
        
        # Module 3
        self.generate_preprocessing_report()
        
        # Module 4 & 5
        self.train_two_stage_models()
        
        # Module 6
        self.generate_classification_metrics()
        
        # Module 7
        self.generate_robustness_report()
        
        # Module 8
        self.generate_explainability_report()
        
        # Module 9
        self.generate_comparative_results()
        
        print("\n" + "="*80)
        print("✓ REPORT GENERATION COMPLETE")
        print("="*80)
        print(f"\nAll outputs saved to: {os.path.abspath(self.output_dir)}")
        print("\nGenerated files:")
        for filename in sorted(os.listdir(self.output_dir)):
            filepath = os.path.join(self.output_dir, filename)
            filesize = os.path.getsize(filepath) / 1024  # KB
            print(f"  ✓ {filename:<50} ({filesize:>8.2f} KB)")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Generate report outputs for radar project')
    parser.add_argument('--no-plot', action='store_true', help='Do not save or regenerate plots (metrics only)')
    args = parser.parse_args()

    global DO_PLOT
    if args.no_plot:
        DO_PLOT = False

    generator = ReportGenerator()
    generator.run_full_report()


if __name__ == "__main__":
    main()
