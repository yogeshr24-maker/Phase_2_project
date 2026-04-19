"""
preprocessing_example.py

Demonstration of how to use the radar dataset preprocessing module.
Shows typical usage patterns for loading, validating, and preparing
the radar dataset for machine learning model training.
"""

from radar_dataset import preprocess_radar_dataset
import numpy as np
import pandas as pd


def example_basic_preprocessing():
    """
    Example 1: Basic preprocessing with default parameters
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: BASIC PREPROCESSING")
    print("="*70)
    
    # Run complete preprocessing pipeline
    results = preprocess_radar_dataset(
        csv_path="radar_dataset_2000_each.csv",
        test_size=0.2,
        scaling_method='standard',
        random_state=42
    )
    
    # Access the results
    X_train = results['X_train']
    X_test = results['X_test']
    y_train = results['y_train']
    y_test = results['y_test']
    
    print("\n✓ Ready to use data for model training:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  X_test: {X_test.shape}")
    print(f"  y_test: {y_test.shape}")
    
    return results


def example_minmax_scaling():
    """
    Example 2: Preprocessing with MinMax scaling (0-1 normalization)
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: PREPROCESSING WITH MINMAX SCALING")
    print("="*70)
    
    results = preprocess_radar_dataset(
        csv_path="radar_dataset_2000_each.csv",
        test_size=0.25,  # 75/25 split
        scaling_method='minmax',  # Use MinMax instead of StandardScaler
        random_state=42
    )
    
    print("\n✓ Data preprocessed with MinMax scaling (0-1 range)")
    print(f"  Feature ranges after scaling: [0, 1]")
    print(f"  Useful for: Neural networks, image-based models")
    
    return results


def example_custom_split():
    """
    Example 3: Preprocessing with custom train-test split ratio
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: PREPROCESSING WITH CUSTOM SPLIT RATIO")
    print("="*70)
    
    # 70/30 split instead of default 80/20
    results = preprocess_radar_dataset(
        csv_path="radar_dataset_2000_each.csv",
        test_size=0.30,  # 30% for testing, 70% for training
        scaling_method='standard',
        random_state=42
    )
    
    print("\n✓ Data split with custom ratio (70/30)")
    
    return results


def example_access_metadata():
    """
    Example 4: Accessing preprocessing metadata and statistics
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: ACCESSING METADATA AND STATISTICS")
    print("="*70)
    
    results = preprocess_radar_dataset(
        csv_path="radar_dataset_2000_each.csv",
        test_size=0.2,
        scaling_method='standard',
        random_state=42
    )
    
    # Access metadata
    dataset_info = results['dataset_info']
    quality_report = results['quality_report']
    scaler = results['scaler']
    
    print("\nDataset Information:")
    print(f"  Total samples: {dataset_info['total_samples']}")
    print(f"  Number of features: {dataset_info['total_features']}")
    print(f"  Number of classes: {dataset_info['n_classes']}")
    print(f"  Class distribution: {dataset_info['class_distribution']}")
    
    print("\nQuality Report:")
    print(f"  Missing values: {len(quality_report['missing_values'])} columns affected")
    print(f"  Infinite values: {len(quality_report['infinite_values'])} columns affected")
    print(f"  NaN values: {len(quality_report['nan_values'])} columns affected")
    
    print("\nScaler Information:")
    print(f"  Scaler type: {type(scaler).__name__}")
    print(f"  Feature means: {scaler.mean_[:3]} ...")
    print(f"  Feature scales: {scaler.scale_[:3]} ...")
    
    return results


def example_inverse_transform():
    """
    Example 5: Inverse transform to get original scale back
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: INVERSE TRANSFORM (UNSCALING DATA)")
    print("="*70)
    
    results = preprocess_radar_dataset(
        csv_path="radar_dataset_2000_each.csv",
        test_size=0.2,
        scaling_method='standard',
        random_state=42
    )
    
    X_train_scaled = results['X_train']
    scaler = results['scaler']
    
    # Inverse transform to get original scale
    X_train_original = scaler.inverse_transform(X_train_scaled)
    X_train_original = pd.DataFrame(X_train_original, columns=X_train_scaled.columns)
    
    print("\nScaled data (first 3 rows):")
    print(X_train_scaled.head(3))
    
    print("\nUnscaled data (first 3 rows):")
    print(X_train_original.head(3))
    
    print("\n✓ Successfully inverted scaling transformation")
    
    return results


def example_save_preprocessed_data():
    """
    Example 6: Save preprocessed data to files for later use
    """
    print("\n" + "="*70)
    print("EXAMPLE 6: SAVING PREPROCESSED DATA")
    print("="*70)
    
    results = preprocess_radar_dataset(
        csv_path="radar_dataset_2000_each.csv",
        test_size=0.2,
        scaling_method='standard',
        random_state=42
    )
    
    # Save processed data
    X_train = results['X_train']
    X_test = results['X_test']
    y_train = results['y_train']
    y_test = results['y_test']
    
    # Save as CSV files
    X_train.to_csv('X_train_scaled.csv', index=False)
    X_test.to_csv('X_test_scaled.csv', index=False)
    y_train.to_csv('y_train.csv', index=False)
    y_test.to_csv('y_test.csv', index=False)
    
    print("\n✓ Preprocessed data saved:")
    print("  - X_train_scaled.csv")
    print("  - X_test_scaled.csv")
    print("  - y_train.csv")
    print("  - y_test.csv")
    
    # Also save scaler for later use
    import pickle
    scaler = results['scaler']
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print("  - scaler.pkl (for transforming new data)")
    
    return results


def example_class_weights():
    """
    Example 7: Calculate class weights for imbalanced datasets
    """
    print("\n" + "="*70)
    print("EXAMPLE 7: CALCULATING CLASS WEIGHTS")
    print("="*70)
    
    results = preprocess_radar_dataset(
        csv_path="radar_dataset_2000_each.csv",
        test_size=0.2,
        scaling_method='standard',
        random_state=42
    )
    
    y_train = results['y_train']
    
    # Calculate class weights using sklearn
    from sklearn.utils.class_weight import compute_class_weight
    
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    
    print("\nClass weights (for handling imbalance):")
    for cls, weight in zip(classes, weights):
        print(f"  Class {cls}: {weight:.4f}")
    
    print("\n✓ Weights calculated successfully")
    print("  Use these weights in model training for balanced performance")
    
    return results


def main():
    """
    Run all preprocessing examples
    """
    print("\n" + "="*70)
    print("RADAR DATASET PREPROCESSING EXAMPLES")
    print("="*70)
    print("\nThis script demonstrates how to use the preprocessing module")
    print("in various scenarios before training ML models.")
    
    # Uncomment to run specific examples
    
    # Example 1: Basic preprocessing
    example_basic_preprocessing()
    
    # Example 2: MinMax scaling
    example_minmax_scaling()
    
    # Example 3: Custom split ratio
    example_custom_split()
    
    # Example 4: Access metadata
    example_access_metadata()
    
    # Example 5: Inverse transform
    example_inverse_transform()
    
    # Example 6: Save preprocessed data
    example_save_preprocessed_data()
    
    # Example 7: Calculate class weights
    example_class_weights()
    
    print("\n" + "="*70)
    print("ALL EXAMPLES COMPLETED")
    print("="*70)
    print("\nThe preprocessed data is ready for machine learning model training!")


if __name__ == "__main__":
    main()
