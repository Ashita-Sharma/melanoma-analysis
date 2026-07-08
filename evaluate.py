import json
import numpy as np
import matplotlib.pyplot as plt

# Loading results
with open('training_results.json', 'r') as f:
    results = json.load(f)

DATA_TIERS  = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]
TIER_LABELS = ['100%', '50%', '25%', '10%', '5%', '1%']

# Taking mean and std test accuracy
means, stds = [], []

for tier in DATA_TIERS:
    tier_key = str(tier)
    # Final test accuracy from each seed
    final_accs = [run['test_acc'][-1] for run in results[tier_key]]
    means.append(np.mean(final_accs))
    stds.append(np.std(final_accs))

means = np.array(means)
stds  = np.array(stds)

# Data Efficiency Curve
plt.figure(figsize=(10, 6))
plt.plot(TIER_LABELS, means * 100, 'b-o',
         linewidth=2, markersize=8, label='LeNet-5')
plt.fill_between(range(len(TIER_LABELS)),
                 (means - stds) * 100,
                 (means + stds) * 100,
                 alpha=0.2, color='blue', label='±1 std')
plt.xlabel('Training Data Size', fontsize=13)
plt.ylabel('Test Accuracy (%)', fontsize=13)
plt.title('LeNet-5 Classification Accuracy vs Training Data Size\n(HAM10000, 7 classes)',
          fontsize=14)
plt.ylim(60, 80)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('data_efficiency_curve.png', dpi=150)
plt.show()
print("Saved data_efficiency_curve.png")

# Learning Curves
plt.figure(figsize=(12, 5))

# Train loss
plt.subplot(1, 2, 1)
for i, run in enumerate(results['1.0']):
    plt.plot(run['train_loss'], alpha=0.7, label=f'Seed {i+1}')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Training Loss', fontsize=12)
plt.title('LeNet-5 Training Loss (100% data)', fontsize=13)
plt.legend()
plt.grid(True, alpha=0.3)

# Test accuracy
plt.subplot(1, 2, 2)
for i, run in enumerate(results['1.0']):
    plt.plot([a * 100 for a in run['test_acc']],
             alpha=0.7, label=f'Seed {i+1}')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Test Accuracy (%)', fontsize=12)
plt.title('LeNet-5 Test Accuracy (100% data)', fontsize=13)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('learning_curves_100pct.png', dpi=150)
plt.show()
print("Saved learning_curves_100pct.png")

# Summary table
print("\n" + "="*55)
print(f"{'Tier':<10} {'Samples':<12} {'Mean Acc':>10} {'Std':>8}")
print("="*55)
sample_counts = [8012, 4006, 2003, 801, 400, 80]
for label, samples, mean, std in zip(TIER_LABELS, sample_counts, means, stds):
    print(f"{label:<10} {samples:<12} {mean*100:>9.2f}% {std*100:>7.2f}%")
print("="*55)

# Loading RF results
with open('rf_results.json', 'r') as f:
    rf_results = json.load(f)

DATA_TIERS  = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]
TIER_LABELS = ['100%', '50%', '25%', '10%', '5%', '1%']

rf_means, rf_stds = [], []
for tier in DATA_TIERS:
    accs = [run['test_acc'] for run in rf_results[str(tier)]]
    rf_means.append(np.mean(accs))
    rf_stds.append(np.std(accs))

rf_means = np.array(rf_means)
rf_stds  = np.array(rf_stds)

# Combined comparison plot
plt.figure(figsize=(10, 6))

# LeNet-5
plt.plot(TIER_LABELS, means * 100, 'b-o',
         linewidth=2, markersize=8, label='LeNet-5 (CNN)')
plt.fill_between(range(len(TIER_LABELS)),
                 (means - stds) * 100,
                 (means + stds) * 100,
                 alpha=0.15, color='blue')

# Random Forest
plt.plot(TIER_LABELS, rf_means * 100, 'r-s',
         linewidth=2, markersize=8, label='Random Forest')
plt.fill_between(range(len(TIER_LABELS)),
                 (rf_means - rf_stds) * 100,
                 (rf_means + rf_stds) * 100,
                 alpha=0.15, color='red')

plt.xlabel('Training Data Size', fontsize=13)
plt.ylabel('Test Accuracy (%)', fontsize=13)
plt.title('LeNet-5 vs Random Forest: Data Efficiency Comparison\n(HAM10000, 7 classes)',
          fontsize=14)
plt.ylim(45, 80)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig('comparison_plot.png', dpi=150)
plt.show()
print("Saved comparison_plot.png")

# Final Summary
print("\n" + "="*65)
print(f"{'Tier':<8} {'Samples':<10} {'LeNet-5':>10} {'RF':>10} {'Gap':>8}")
print("="*65)
sample_counts = [8012, 4006, 2003, 801, 400, 80]
for label, samples, lm, rm in zip(TIER_LABELS, sample_counts,
                                   means, rf_means):
    gap = (lm - rm) * 100
    print(f"{label:<8} {samples:<10} {lm*100:>9.2f}% {rm*100:>9.2f}% {gap:>+7.2f}%")
print("="*65)