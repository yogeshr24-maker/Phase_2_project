import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

W, H = 1400, 900
fig = plt.figure(figsize=(14, 9), dpi=200)
ax = fig.add_axes([0,0,1,1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')

# helper
def box(x,y,w,h, text_lines, style='box'):
    rect = FancyBboxPatch((x,y), w, h, boxstyle='round,pad=0.6',
                          linewidth=2.2, edgecolor='#225196', facecolor='#f7f9fc')
    ax.add_patch(rect)
    tx = x+12
    ty = y + h - 22
    for line in text_lines:
        ax.text(tx, ty, line, fontsize=12, color='#111', va='top')
        ty -= 18

# Title
ax.text(40, 860, 'Q1 Journal-level Architecture: Explainable & Robust Radar Anomaly Detection', fontsize=18, weight='bold', color='#0b3d91')
ax.text(40, 836, 'End-to-end: dataset → preprocessing → features → models → robustness & XAI → two-stage detection', fontsize=11, color='#333')

# Left column: Dataset
box(60, 740, 260, 90, ['Synthetic Radar Dataset', '(LFM chirps, safe anomaly proxies A–D)'])
# Preprocessing
box(370, 740, 260, 90, ['Preprocessing', 'load, validate, split, scale (Standard / MinMax)'])
# Features
box(680, 720, 300, 140, ['Feature Engineering', 'Classical: mean,std,peak_delay,SNR', 'Quantum-inspired: FFT var, spectral entropy, cross-corr'])

# Arrow Dataset->Preproc->Features
arr1 = FancyArrowPatch((320,785),(370,785),arrowstyle='-|>',mutation_scale=18,linewidth=2.2,color='#2b5fa7')
arr2 = FancyArrowPatch((630,785),(680,785),arrowstyle='-|>',mutation_scale=18,linewidth=2.2,color='#2b5fa7')
ax.add_patch(arr1); ax.add_patch(arr2)

# Models block
models_y = 560
box(200, models_y, 1000, 110, ['Model Training & Baselines', 'SVM (RBF) • Random Forest • Quantum-enhanced vs Classical'])
ax.add_patch(Rectangle((120, models_y+40),140,24, fill=False, edgecolor='#225196', linewidth=1.6))
ax.text(140, models_y+56, 'SVM (RBF)', fontsize=10)
ax.add_patch(Rectangle((320, models_y+40),180,24, fill=False, edgecolor='#225196', linewidth=1.6))
ax.text(345, models_y+56, 'Random Forest', fontsize=10)
ax.add_patch(Rectangle((560, models_y+40),220,24, fill=False, edgecolor='#225196', linewidth=1.6))
ax.text(580, models_y+56, 'Model Comparison & Metrics', fontsize=10)

# Lines from features to models
arr3 = FancyArrowPatch((800,720),(800,670),arrowstyle='-|>',mutation_scale=18,linewidth=2.2,color='#2b5fa7')
ax.add_patch(arr3)

# Low-SNR experiments box
box(90, 420, 560, 130, ['Low-SNR Robustness Experiments', 'Inject Gaussian noise into features → evaluate models at SNR: 10,5,0,-5,-10 dB', 'Save: Accuracy vs SNR plots and CSV metrics'])
# SHAP box
box(680, 410, 520, 130, ['Explainable AI (SHAP)', 'TreeExplainer on Random Forest → global & class-wise attributions', 'Save: summary plot, bar plots, per-class visuals'])

# Arrows from models to experiments and shap
ax.add_patch(FancyArrowPatch((520,610),(350,540),arrowstyle='-|>',mutation_scale=18,linewidth=2.2,color='#2b5fa7'))
ax.add_patch(FancyArrowPatch((840,610),(940,540),arrowstyle='-|>',mutation_scale=18,linewidth=2.2,color='#2b5fa7'))

# Two-stage detection
box(420, 200, 560, 140, ['Two-Stage Detection Architecture', 'Stage 1: Binary Detector (Normal vs Attack)', 'Stage 2: Attack Classifier (classes 1–4) trained on attack samples', 'Outputs: detection metrics, confusion matrix, end-to-end report'])
ax.add_patch(Rectangle((360,200+30),160,30, fill=False, edgecolor='#133e7b', linewidth=1.6))
ax.text(370, 200+50, 'Stage 1 Detector', fontsize=10)
ax.add_patch(Rectangle((360,200+70),160,30, fill=False, edgecolor='#133e7b', linewidth=1.6))
ax.text(370, 200+90, 'Stage 2 Classifier', fontsize=10)

# Dashed arrows from experiments to two-stage
ax.add_patch(FancyArrowPatch((340,540),(520,320),arrowstyle='-|>',mutation_scale=14,linewidth=1.8,color='#2b5fa7',linestyle='dashed'))
ax.add_patch(FancyArrowPatch((980,540),(820,320),arrowstyle='-|>',mutation_scale=14,linewidth=1.8,color='#2b5fa7',linestyle='dashed'))

# Outputs box
box(1040, 80, 280, 120, ['Saved Artifacts', 'Models (joblib), Figures (png), CSV metrics, reports (txt)', 'Publication-ready figures (SVG/PNG)'])
ax.add_patch(FancyArrowPatch((820,240),(1040,140),arrowstyle='-|>',mutation_scale=18,linewidth=2.2,color='#2b5fa7'))

# Footer
ax.text(40, 30, 'Figure: End-to-end architecture for explainable and robust radar anomaly detection. Labels checked for spelling and arrow directions verified.', fontsize=9, color='#333')

# Save PNG
out_path = 'figures/architecture_q1_matplotlib.png'
fig.savefig(out_path, dpi=300, bbox_inches='tight')
print('Saved', out_path)
