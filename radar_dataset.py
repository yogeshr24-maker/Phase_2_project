"""radar_dataset.py

Safe, modular radar LFM generator + feature extraction + dataset pipeline.
This file generates a labeled CSV suitable for ML training using
non-actionable synthetic anomaly proxies instead of real EW attack code.

Includes preprocessing utilities for loading, validating, and preparing data
for machine learning model training.
"""
import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import rfft, rfftfreq
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import warnings


def generate_lfm_chirp(fs, pulse_duration, f0, f1, amplitude=1.0):
    t = np.arange(0, pulse_duration, 1.0 / fs)
    k = (f1 - f0) / pulse_duration
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t ** 2)
    sig = amplitude * np.cos(phase)
    return t, sig


def add_thermal_noise(sig, snr_db, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    sig_power = np.mean(sig ** 2)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = sig_power / (snr_linear + 1e-12)
    noise = rng.normal(scale=np.sqrt(noise_power), size=sig.shape)
    return sig + noise


def spectral_entropy(x, nfft=None):
    if nfft is None:
        nfft = len(x)
    psd = np.abs(np.fft.rfft(x, n=nfft)) ** 2
    psd_sum = psd.sum()
    if psd_sum <= 0:
        return 0.0
    p = psd / psd_sum
    p = p[p > 0]
    ent = -np.sum(p * np.log2(p))
    return ent / np.log2(len(psd) + 1e-12)


def extract_features(tx_sig, rx_sig, fs):
    features = {}
    rx_abs = np.abs(rx_sig)
    features['mean_amplitude'] = float(np.mean(rx_abs))
    features['std_amplitude'] = float(np.std(rx_abs))
    peak_idx = int(np.argmax(rx_abs))
    features['peak_delay_s'] = float(peak_idx / fs)
    spec = np.abs(rfft(rx_sig))
    features['fft_variance'] = float(np.var(spec))
    features['spectral_entropy'] = float(spectral_entropy(rx_sig))
    corr = signal.correlate(rx_sig, tx_sig, mode='full')
    denom = (np.linalg.norm(tx_sig) * (np.linalg.norm(rx_sig) + 1e-12))
    corr = corr / (denom + 1e-12)
    features['max_cross_corr'] = float(np.max(np.abs(corr)))
    sig_power = np.mean(tx_sig ** 2)
    resampled_tx = signal.resample(tx_sig, len(rx_sig))
    noise_est = rx_sig - resampled_tx
    noise_power = np.mean(noise_est ** 2)
    features['snr_est_db'] = float(10 * np.log10((sig_power + 1e-12) / (noise_power + 1e-12)))
    return features


def apply_anomaly_proxy(sig, fs, kind, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    sig = sig.copy()
    N = len(sig)
    if kind == "A":
        for _ in range(rng.integers(1, 4)):
            start = int(rng.integers(0, max(1, N // 2)))
            length = int(rng.integers(max(1, N // 20), max(2, N // 5)))
            burst = rng.normal(scale=2.0 * np.std(sig), size=min(length, N - start))
            sig[start:start + len(burst)] += burst
    elif kind == "B":
        seg_len = max(1, N // 5)
        start = int(rng.integers(0, max(1, N - seg_len)))
        segment = sig[start:start + seg_len]
        factor = rng.uniform(0.9, 1.1)
        warped = resample(segment, int(max(1, seg_len * factor)))
        end = start + len(warped)
        if end <= N:
            sig[start:end] = warped
        else:
            sig[start:] = warped[:N - start]
    elif kind == "C":
        f = rng.uniform(0, fs / 2)
        bw = rng.uniform(0.01, 0.1) * (fs / 2)
        freqs = rfftfreq(N, 1.0 / fs)
        H = np.ones_like(freqs)
        mask = np.exp(-0.5 * ((freqs - f) / (bw / 2 + 1e-12)) ** 2)
        H *= (1 - 0.6 * mask)
        spec = rfft(sig)
        sig = np.fft.irfft(spec * H, n=N)
    elif kind == "D":
        noise = rng.normal(scale=3.0 * np.std(sig), size=N)
        sig = sig + noise
    return sig


def generate_dataset_csv(
    out_csv,
    n_per_class=200,
    fs=1e6,
    pulse_duration=1e-3,
    f0=0,
    f1=100e3,
    snr_db_normal=20,
    rng_seed=12345
):
    rng = np.random.default_rng(rng_seed)
    rows = []
    tx_t, tx = generate_lfm_chirp(fs=int(fs), pulse_duration=pulse_duration, f0=f0, f1=f1, amplitude=1.0)
    for label in range(5):
        for i in range(n_per_class):
            rx = add_thermal_noise(tx, snr_db=snr_db_normal, rng=rng)
            if label == 0:
                rx_final = rx
            else:
                kind = ["A", "B", "C", "D"][label - 1]
                rx_final = apply_anomaly_proxy(rx, fs=int(fs), kind=kind, rng=rng)
            feats = extract_features(tx, rx_final, fs=int(fs))
            feats['label'] = label
            rows.append(feats)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    df = generate_dataset_csv("radar_dataset_safe_proxies.csv", n_per_class=100, fs=1e6, pulse_duration=1e-3)
    print("Saved dataset with shape:", df.shape)


# ============================================================================
# PREPROCESSING MODULE: Load, validate, and prepare radar dataset for ML
# ============================================================================

def load_radar_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load radar dataset from CSV file.
    
    Parameters
    ----------
    csv_path : str
        Path to the CSV file containing the radar dataset
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing the loaded dataset
    """
    try:
        df = pd.read_csv(csv_path)
        print(f"✓ Dataset loaded successfully from {csv_path}")
        return df
    except FileNotFoundError:
        print(f"✗ Error: File not found at {csv_path}")
        raise
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        raise


def verify_dataset_shape_and_balance(df: pd.DataFrame) -> dict:
    """
    Verify dataset shape and check for class balance.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataset
        
    Returns
    -------
    dict
        Dictionary containing shape info and class distribution
    """
    print("\n" + "="*60)
    print("DATASET OVERVIEW")
    print("="*60)
    
    shape = df.shape
    print(f"Dataset shape: {shape[0]} samples × {shape[1]} features")
    
    # Check for label column
    if 'label' not in df.columns:
        raise ValueError("Dataset must contain a 'label' column")
    
    # Class distribution
    class_dist = df['label'].value_counts().sort_index()
    print(f"\nClass distribution:")
    for label, count in class_dist.items():
        percentage = (count / len(df)) * 100
        print(f"  Class {label}: {count} samples ({percentage:.1f}%)")
    
    # Check class balance
    distribution_stats = {
        'total_samples': shape[0],
        'total_features': shape[1],
        'n_classes': df['label'].nunique(),
        'class_distribution': class_dist.to_dict()
    }
    
    # Calculate imbalance ratio
    min_class = class_dist.min()
    max_class = class_dist.max()
    imbalance_ratio = max_class / min_class
    print(f"\nImbalance ratio (max/min): {imbalance_ratio:.2f}")
    
    if imbalance_ratio > 1.5:
        print("⚠ Warning: Significant class imbalance detected")
    else:
        print("✓ Classes are relatively balanced")
    
    return distribution_stats


def check_missing_and_invalid_values(df: pd.DataFrame) -> dict:
    """
    Check for missing, NaN, inf, and invalid values in the dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataset
        
    Returns
    -------
    dict
        Dictionary containing information about data quality
    """
    print("\n" + "="*60)
    print("DATA QUALITY CHECK")
    print("="*60)
    
    quality_report = {}
    
    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.any():
        print("\nMissing values:")
        print(missing_values[missing_values > 0])
        quality_report['missing_values'] = missing_values[missing_values > 0].to_dict()
    else:
        print("\n✓ No missing values found")
        quality_report['missing_values'] = {}
    
    # Check for infinite values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_mask = np.isinf(df[numeric_cols])
    inf_count = inf_mask.sum()
    
    if inf_count.any():
        print("\nInfinite values detected:")
        print(inf_count[inf_count > 0])
        quality_report['infinite_values'] = inf_count[inf_count > 0].to_dict()
    else:
        print("✓ No infinite values found")
        quality_report['infinite_values'] = {}
    
    # Check for NaN values after operations
    nan_mask = np.isnan(df[numeric_cols])
    nan_count = nan_mask.sum()
    
    if nan_count.any():
        print("\nNaN values detected:")
        print(nan_count[nan_count > 0])
        quality_report['nan_values'] = nan_count[nan_count > 0].to_dict()
    else:
        print("✓ No NaN values found")
        quality_report['nan_values'] = {}
    
    # Display basic statistics
    print("\nFeature statistics:")
    print(df[numeric_cols].describe().round(4))
    quality_report['statistics'] = df[numeric_cols].describe().to_dict()
    
    return quality_report


def separate_features_and_labels(df: pd.DataFrame) -> tuple:
    """
    Separate features (X) and labels (y) from the dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataset with 'label' column
        
    Returns
    -------
    tuple
        (X, y) where X is feature matrix and y is label vector
    """
    print("\n" + "="*60)
    print("FEATURES AND LABELS SEPARATION")
    print("="*60)
    
    if 'label' not in df.columns:
        raise ValueError("Dataset must contain a 'label' column")
    
    # Separate features and labels
    X = df.drop('label', axis=1).copy()
    y = df['label'].copy()
    
    print(f"Features shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Feature names: {list(X.columns)}")
    print(f"✓ Features and labels separated successfully")
    
    return X, y


def apply_feature_scaling(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                         method: str = 'standard') -> tuple:
    """
    Apply feature scaling or normalization to training and test sets.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features
    X_test : pd.DataFrame
        Test features
    method : str, default='standard'
        Scaling method: 'standard' (z-score) or 'minmax' (0-1 range)
        
    Returns
    -------
    tuple
        (X_train_scaled, X_test_scaled, scaler)
    """
    print("\n" + "="*60)
    print(f"FEATURE SCALING ({method.upper()})")
    print("="*60)
    
    if method == 'standard':
        scaler = StandardScaler()
        print("Using StandardScaler (z-score normalization)")
    elif method == 'minmax':
        scaler = MinMaxScaler()
        print("Using MinMaxScaler (0-1 normalization)")
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    # Fit scaler on training data and transform both sets
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame to preserve feature names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    print(f"✓ Scaling applied successfully")
    print(f"\nTraining set statistics (after scaling):")
    print(X_train_scaled.describe().round(4))
    print(f"\nTest set statistics (after scaling):")
    print(X_test_scaled.describe().round(4))
    
    return X_train_scaled, X_test_scaled, scaler


def split_train_test(X: pd.DataFrame, y: pd.Series, 
                     test_size: float = 0.2, 
                     random_state: int = 42,
                     stratify: bool = True) -> tuple:
    """
    Split dataset into training and testing sets with optional stratification.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Label vector
    test_size : float, default=0.2
        Proportion of data to use for testing
    random_state : int, default=42
        Random seed for reproducibility
    stratify : bool, default=True
        Whether to use stratified split (maintains class distribution)
        
    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    print("\n" + "="*60)
    print("TRAIN-TEST SPLIT")
    print("="*60)
    
    stratify_arg = y if stratify else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg
    )
    
    print(f"Training set: {X_train.shape[0]} samples ({(1-test_size)*100:.0f}%)")
    print(f"Test set: {X_test.shape[0]} samples ({test_size*100:.0f}%)")
    
    print(f"\nTraining set class distribution:")
    train_dist = y_train.value_counts().sort_index()
    for label, count in train_dist.items():
        print(f"  Class {label}: {count} samples")
    
    print(f"\nTest set class distribution:")
    test_dist = y_test.value_counts().sort_index()
    for label, count in test_dist.items():
        print(f"  Class {label}: {count} samples")
    
    if stratify:
        print("\n✓ Stratified split applied (maintains class distribution)")
    else:
        print("\n✓ Random split applied")
    
    return X_train, X_test, y_train, y_test


def preprocess_radar_dataset(csv_path: str, 
                             test_size: float = 0.2,
                             scaling_method: str = 'standard',
                             random_state: int = 42) -> dict:
    """
    Complete preprocessing pipeline for radar dataset.
    
    This function orchestrates all preprocessing steps:
    1. Load dataset from CSV
    2. Verify dataset shape and class balance
    3. Check for missing/invalid values
    4. Separate features and labels
    5. Split into train/test sets
    6. Apply feature scaling
    
    Parameters
    ----------
    csv_path : str
        Path to the radar dataset CSV file
    test_size : float, default=0.2
        Proportion of data for testing (0.2 = 80/20 split)
    scaling_method : str, default='standard'
        Feature scaling method: 'standard' or 'minmax'
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns
    -------
    dict
        Dictionary containing all preprocessed data and metadata:
        - 'X_train': scaled training features
        - 'X_test': scaled test features
        - 'y_train': training labels
        - 'y_test': test labels
        - 'scaler': fitted scaler object
        - 'dataset_info': dataset statistics
        - 'quality_report': data quality information
    """
    print("\n" + "="*70)
    print("RADAR DATASET PREPROCESSING PIPELINE")
    print("="*70)
    
    # Step 1: Load dataset
    df = load_radar_dataset(csv_path)
    
    # Step 2: Verify dataset shape and class balance
    dataset_info = verify_dataset_shape_and_balance(df)
    
    # Step 3: Check for missing/invalid values
    quality_report = check_missing_and_invalid_values(df)
    
    # Step 4: Separate features and labels
    X, y = separate_features_and_labels(df)
    
    # Step 5: Split into train/test sets
    X_train, X_test, y_train, y_test = split_train_test(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=True
    )
    
    # Step 6: Apply feature scaling
    X_train_scaled, X_test_scaled, scaler = apply_feature_scaling(
        X_train, X_test, 
        method=scaling_method
    )
    
    print("\n" + "="*70)
    print("PREPROCESSING COMPLETE")
    print("="*70)
    
    # Return all results
    preprocessing_results = {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'dataset_info': dataset_info,
        'quality_report': quality_report,
        'original_df': df,
        'X_original': X,
        'y': y
    }
    
    return preprocessing_results


if __name__ == "__main__":
    # Example: Generate and preprocess dataset
    print("Generating synthetic radar dataset...")
    df = generate_dataset_csv("radar_dataset_safe_proxies.csv", n_per_class=100, fs=1e6, pulse_duration=1e-3)
    print("Saved dataset with shape:", df.shape)
    
    # Preprocess the generated dataset
    print("\n" + "="*70)
    print("Starting preprocessing pipeline...")
    print("="*70)
    
    results = preprocess_radar_dataset(
        csv_path="radar_dataset_2000_each.csv",
        test_size=0.2,
        scaling_method='standard',
        random_state=42
    )
    
    print("\nPreprocessing results summary:")
    print(f"  X_train shape: {results['X_train'].shape}")
    print(f"  X_test shape: {results['X_test'].shape}")
    print(f"  y_train shape: {results['y_train'].shape}")
    print(f"  y_test shape: {results['y_test'].shape}")
    print(f"\nData is ready for machine learning model training!")

