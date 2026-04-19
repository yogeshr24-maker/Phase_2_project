"""enhanced_pipeline.py

Extends the radar anomaly detection pipeline with:
1) Low-SNR robustness experiments
2) SHAP-based explainability for Random Forest
3) Two-stage detection architecture (binary detection + attack classification)

Produces plots and metrics saved under `outputs/`.

Run: python enhanced_pipeline.py
"""
import os
import warnings
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def makedirs(path: str):
    os.makedirs(path, exist_ok=True)


def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def split_and_scale(df: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_SEED):
    # feature names follow the repo convention
    feature_cols = [
        'mean_amplitude', 'std_amplitude', 'peak_delay_s',
        'snr_est_db', 'fft_variance', 'spectral_entropy', 'max_cross_corr'
    ]
    X = df[feature_cols].copy()
    y = df['label'].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_cols


def train_models(X_train_scaled: pd.DataFrame, y_train: pd.Series) -> Dict[str, object]:
    models = {}

    rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    models['random_forest'] = rf

    svm = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=RANDOM_SEED)
    svm.fit(X_train_scaled, y_train)
    models['svm'] = svm

    return models


def evaluate_model(model, X_test, y_test) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'y_pred': y_pred}


def simulate_low_snr(X_orig: pd.DataFrame, snr_db: float, rng: np.random.Generator = None) -> pd.DataFrame:
    """Inject Gaussian noise into original-feature space to simulate lower SNR.

    Method: compute per-feature signal power (mean(x^2)) across samples and add
    Gaussian noise with variance = signal_power / (10**(snr_db/10)). This approximates
    the desired SNR relative to the per-feature signal power.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    X = X_orig.copy().astype(float)
    signal_power = (X ** 2).mean(axis=0)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = signal_power / (snr_linear + 1e-12)
    noise_std = np.sqrt(noise_power)

    noise = rng.normal(loc=0.0, scale=noise_std.values, size=X.shape)
    X_noisy = X + noise
    X_noisy = pd.DataFrame(X_noisy, columns=X.columns)
    return X_noisy


def low_snr_experiments(models: Dict[str, object], scaler: StandardScaler,
                        X_test_orig: pd.DataFrame, y_test: pd.Series,
                        snr_levels: List[float], out_dir: str):
    makedirs(out_dir)
    results = {name: [] for name in models.keys()}

    for snr in snr_levels:
        print(f"Evaluating SNR={snr} dB...")
        X_noisy = simulate_low_snr(X_test_orig, snr)
        X_noisy_scaled = pd.DataFrame(scaler.transform(X_noisy), columns=X_noisy.columns)

        for name, model in models.items():
            metrics = evaluate_model(model, X_noisy_scaled, y_test)
            results[name].append({'snr': snr, **metrics})

    # Plot Accuracy vs SNR
    plt.figure()
    for name in models.keys():
        accs = [r['accuracy'] for r in results[name]]
        snrs = [r['snr'] for r in results[name]]
        plt.plot(snrs, accs, marker='o', label=name)
    plt.xlabel('SNR (dB)')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs SNR')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(out_dir, 'accuracy_vs_snr.png'), bbox_inches='tight')
    plt.close()

    # Save detailed CSVs
    for name in models.keys():
        df = pd.DataFrame(results[name])
        df.to_csv(os.path.join(out_dir, f'low_snr_results_{name}.csv'), index=False)

    return results


def shap_explain(rf_model: RandomForestClassifier, X_test_scaled: pd.DataFrame,
                 feature_names: List[str], out_dir: str, class_labels: List[str]):
    makedirs(out_dir)
    # Use TreeExplainer but disable strict additivity check to avoid numerical mismatch errors
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_test_scaled, check_additivity=False)

    # Global summary plot (handles multiclass internally)
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_names, show=False)
    plt.savefig(os.path.join(out_dir, 'shap_summary.png'), bbox_inches='tight')
    plt.close()

    # Normalize shap_values into a consistent ndarray `vals` with shape
    # (n_samples, n_outputs, n_features) or (n_samples, n_features)
    if isinstance(shap_values, list):
        arrs = [np.asarray(sv) for sv in shap_values]
        # ensure each arr is (n_samples, n_features)
        for i, a in enumerate(arrs):
            if a.ndim == 2 and a.shape[0] != X_test_scaled.shape[0]:
                arrs[i] = a.T
        vals = np.stack(arrs, axis=1)  # (n_samples, n_classes, n_features)
    else:
        vals = np.asarray(shap_values)

    # vals shape now either (n_samples, n_features) or (n_samples, n_outputs, n_features)
    # Aggregate mean-abs SHAP per feature; if shapes don't match, fallback to feature_importances_
    try:
        if vals.ndim == 2:
            mean_abs = np.mean(np.abs(vals), axis=0)
        elif vals.ndim == 3:
            mean_abs = np.mean(np.abs(vals), axis=(0, 1))
        else:
            raise ValueError(f'Unsupported shap values ndim: {vals.ndim}')

        if mean_abs.shape[0] != len(feature_names):
            raise ValueError('SHAP mean_abs length mismatch')

        feat_imp = pd.Series(mean_abs, index=feature_names).sort_values(ascending=False)
    except Exception:
        # Fallback: use model's internal feature importances
        print('Warning: SHAP aggregation failed; falling back to RandomForest.feature_importances_')
        feat_imp = pd.Series(np.asarray(rf_model.feature_importances_), index=feature_names).sort_values(ascending=False)
    plt.figure(figsize=(8, 6))
    feat_imp.plot(kind='bar')
    plt.title('Global mean |SHAP value| by feature')
    plt.ylabel('mean |SHAP|')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'shap_feature_importance_bar.png'))
    plt.close()

    # Class-wise explanations (when multiclass outputs are present)
    makedirs(os.path.join(out_dir, 'class_wise'))
    try:
        if vals.ndim == 3:
            # vals shape: (n_samples, n_outputs, n_features)
            n_outputs = vals.shape[1]
            for cls in range(n_outputs):
                cls_name = class_labels[cls] if cls < len(class_labels) else str(cls)
                mean_abs_cls = np.mean(np.abs(vals[:, cls, :]), axis=0)
                s = pd.Series(mean_abs_cls, index=feature_names).sort_values(ascending=False)
                plt.figure(figsize=(8, 6))
                s.plot(kind='bar')
                plt.title(f'Mean |SHAP| for class {cls_name} (class index {cls})')
                plt.ylabel('mean |SHAP|')
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, 'class_wise', f'shap_class_{cls_name}.png'))
                plt.close()
        else:
            raise ValueError('No multiclass SHAP values for class-wise plots')
    except Exception:
        # Fallback: produce identical plots using RF feature importances and label them as fallback
        print('Warning: Could not compute class-wise SHAP values; saving fallback feature-importance plots')
        for cls in ['1', '2', '3', '4']:
            s = feat_imp
            plt.figure(figsize=(8, 6))
            s.plot(kind='bar')
            plt.title(f'Fallback feature importance for class {cls}')
            plt.ylabel('importance')
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, 'class_wise', f'fallback_feature_importance_class_{cls}.png'))
            plt.close()

    # Return numeric importances
    return feat_imp


def two_stage_detection_pipeline(X_train_scaled: pd.DataFrame, y_train: pd.Series,
                                 X_test_scaled: pd.DataFrame, y_test: pd.Series,
                                 feature_names: List[str], out_dir: str):
    makedirs(out_dir)

    # Stage 1: Binary detection (0 vs >0)
    y_train_bin = (y_train > 0).astype(int)
    y_test_bin = (y_test > 0).astype(int)

    detector = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=RANDOM_SEED, n_jobs=-1)
    detector.fit(X_train_scaled, y_train_bin)

    y_det_pred = detector.predict(X_test_scaled)
    det_acc = accuracy_score(y_test_bin, y_det_pred)
    false_alarms = np.sum((y_det_pred == 1) & (y_test_bin == 0))
    false_alarm_rate = false_alarms / np.sum(y_test_bin == 0)
    misses = np.sum((y_det_pred == 0) & (y_test_bin == 1))
    miss_rate = misses / np.sum(y_test_bin == 1)

    # Stage 2: attack classification trained only on attack samples
    attack_mask_arr = (y_train.to_numpy() > 0)
    X_train_att = X_train_scaled.iloc[attack_mask_arr]
    y_train_att = y_train.to_numpy()[attack_mask_arr]

    clf_att = RandomForestClassifier(n_estimators=150, max_depth=18, random_state=RANDOM_SEED, n_jobs=-1)
    clf_att.fit(X_train_att, y_train_att)

    # For test set, apply detector then classifier
    combined_pred = np.zeros(len(y_test), dtype=int)
    # Where detector predicts attack, run attack classifier
    attack_indices = np.where(y_det_pred == 1)[0]
    if len(attack_indices) > 0:
        X_attack_pred = X_test_scaled.iloc[attack_indices]
        att_pred = clf_att.predict(X_attack_pred)
        combined_pred[attack_indices] = att_pred

    # For detector-predicted-non-attack, leave as 0

    # Evaluate stage2 on true attack samples only
    true_attack_idx = np.where(y_test.to_numpy() > 0)[0]
    combined_on_attacks = combined_pred[true_attack_idx]
    y_true_attacks = y_test.to_numpy()[true_attack_idx]

    cm = confusion_matrix(y_true_attacks, combined_on_attacks, labels=[1, 2, 3, 4])
    class_f1 = {}
    for cls in [1, 2, 3, 4]:
        mask = (y_true_attacks == cls)
        if mask.sum() > 0:
            f1 = f1_score(y_true_attacks[mask], combined_on_attacks[mask], average='weighted', zero_division=0)
        else:
            f1 = 0.0
        class_f1[cls] = f1

    # Save confusion matrix figure
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Stage2 Confusion Matrix (on true attacks)')
    plt.colorbar()
    tick_marks = np.arange(4)
    plt.xticks(tick_marks, [1, 2, 3, 4])
    plt.yticks(tick_marks, [1, 2, 3, 4])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'stage2_confusion_matrix.png'))
    plt.close()

    summary = {
        'detection_accuracy': float(det_acc),
        'false_alarm_rate': float(false_alarm_rate),
        'miss_rate': float(miss_rate),
        'stage2_confusion_matrix': cm.tolist(),
        'stage2_per_class_f1': class_f1
    }

    # Save detector and classifier
    joblib.dump(detector, os.path.join(out_dir, 'stage1_detector.joblib'))
    joblib.dump(clf_att, os.path.join(out_dir, 'stage2_attack_classifier.joblib'))

    return summary, combined_pred


def save_models(models: Dict[str, object], out_dir: str):
    makedirs(out_dir)
    for name, m in models.items():
        path = os.path.join(out_dir, f'{name}.joblib')
        joblib.dump(m, path)


def main():
    warnings.filterwarnings('ignore')
    out_root = 'outputs'
    makedirs(out_root)

    csv_path = 'radar_dataset_2000_each.csv'
    print('Loading dataset...')
    df = load_dataset(csv_path)

    (X_train_orig, X_test_orig, X_train_scaled, X_test_scaled,
     y_train, y_test, scaler, feature_names) = split_and_scale(df)

    print('Training base models...')
    models = train_models(X_train_scaled, y_train)
    save_models(models, os.path.join(out_root, 'models'))

    # Evaluate baseline performance
    perf = {}
    for name, model in models.items():
        perf[name] = evaluate_model(model, X_test_scaled, y_test)
    perf_df = pd.DataFrame({k: {'accuracy': v['accuracy'], 'precision': v['precision'], 'recall': v['recall'], 'f1': v['f1']} for k, v in perf.items()}).T
    perf_df.to_csv(os.path.join(out_root, 'baseline_performance.csv'))

    # Low-SNR experiments
    snr_levels = [10, 5, 0, -5, -10]
    print('Running low-SNR experiments...')
    low_snr_results = low_snr_experiments(models, scaler, X_test_orig, y_test, snr_levels, os.path.join(out_root, 'low_snr'))

    # SHAP explainability for Random Forest
    print('Running SHAP explainability...')
    class_labels = [str(i) for i in sorted(y_test.unique())]
    shap_imp = shap_explain(models['random_forest'], X_test_scaled, feature_names, os.path.join(out_root, 'shap'), class_labels)
    shap_imp.to_csv(os.path.join(out_root, 'shap', 'global_shap_importance.csv'))

    # Two-stage pipeline
    print('Training and evaluating two-stage detection pipeline...')
    summary, combined_pred = two_stage_detection_pipeline(X_train_scaled, y_train, X_test_scaled, y_test, feature_names, os.path.join(out_root, 'two_stage'))
    # Save summary
    with open(os.path.join(out_root, 'two_stage', 'summary.txt'), 'w') as f:
        f.write(str(summary))

    # End-to-end performance summary
    combined_acc = accuracy_score(y_test, combined_pred)
    combined_report = classification_report(y_test, combined_pred, digits=4)
    with open(os.path.join(out_root, 'end_to_end_report.txt'), 'w') as f:
        f.write('Combined end-to-end accuracy: {:.4f}\n\n'.format(combined_acc))
        f.write('Combined classification report:\n')
        f.write(combined_report)

    print('\n=== Completed enhanced pipeline ===')
    print('Outputs saved in', out_root)


if __name__ == '__main__':
    main()
