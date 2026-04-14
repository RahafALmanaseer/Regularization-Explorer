import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (20, 8)
try:
    df = pd.read_csv("data/telecom_churn.csv")
except FileNotFoundError:
    print("FATAL ERROR: 'telecom_churn.csv' not found. Please make sure the file is in the same directory as this script.")
    exit()

if 'customer_id' in df.columns:
    df = df.drop('customer_id', axis=1)

if 'total_charges' in df.columns:
    df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
    df.dropna(subset=['total_charges'], inplace=True)

if 'churned' not in df.columns:
    print("FATAL ERROR: Column 'churned' not found in the dataset. Please check the CSV file.")
    exit()

df['churned'] = df['churned'].apply(lambda x: 1 if str(x).strip().lower() in ['yes', 'true', '1'] else 0)

X = df.drop('churned', axis=1)
y = df['churned']

print("\n--- DIAGNOSTIC CHECK: Analyzing the target variable 'y' ---")
unique_values_in_y = y.unique()
print(f"Unique values found in 'y': {unique_values_in_y}")
print(f"Number of unique values: {len(unique_values_in_y)}")
print("Value counts for 'y':")
print(y.value_counts())
print("----------------------------------------------------------\n")

if len(unique_values_in_y) > 2:
    print("!!! EXECUTION STOPPED !!!")
    print("DIAGNOSIS: The target variable 'y' has more than two unique values.")
    print("This is why 'liblinear' is failing. Please re-check the 'churned' column in your CSV or the data processing steps.")
    exit()

X = pd.get_dummies(X, drop_first=True, dtype=float)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
feature_names = X.columns

C_values = np.logspace(-3, 2, 20)
l1_coefs = []
l2_coefs = []

print("Diagnostic check passed. Starting model training...")

# L1
for c in C_values:
    model = LogisticRegression(penalty='l1', C=c, solver='liblinear', max_iter=1000, random_state=42)
    model.fit(X_scaled, y)
    l1_coefs.append(model.coef_[0])

# L2
for c in C_values:
    model = LogisticRegression(penalty='l2', C=c, solver='liblinear', max_iter=1000, random_state=42)
    model.fit(X_scaled, y)
    l2_coefs.append(model.coef_[0])

print("Training complete.")

l1_coefs = np.array(l1_coefs)
l2_coefs = np.array(l2_coefs)

zeroed_out_first = []
for i in range(l1_coefs.shape[1]):
    first_nonzero_idx = np.where(l1_coefs[:, i] != 0)[0]
    if len(first_nonzero_idx) > 0:
        entry_C = C_values[first_nonzero_idx[0]]
        zeroed_out_first.append((feature_names[i], entry_C))
    else:
        zeroed_out_first.append((feature_names[i], np.inf))

zeroed_out_first.sort(key=lambda x: x[1], reverse=True)

print("\n--- L1 Regularization: Feature Elimination Order ---")
print("Features that are zeroed out for the longest:")
for feature, c_val in zeroed_out_first[:5]:
    if c_val != np.inf:
        print(f"- {feature} (becomes non-zero at C ≈ {c_val:.4f})")
    else:
        print(f"- {feature} (remains zero across all C values)")

fig, axes = plt.subplots(1, 2, sharey=True)
fig.suptitle('Regularization Path for Logistic Regression Coefficients', fontsize=16)

# L1 (Lasso)
for i in range(l1_coefs.shape[1]):
    axes[0].plot(C_values, l1_coefs[:, i], label=feature_names[i])
axes[0].set_xscale('log')
axes[0].set_title('L1 (Lasso) Regularization')
axes[0].set_xlabel('C (Inverse of Regularization Strength)')
axes[0].set_ylabel('Coefficient Value')
axes[0].axhline(0, color='black', linestyle='--', linewidth=0.8)

# L2 (Ridge)
for i in range(l2_coefs.shape[1]):
    axes[1].plot(C_values, l2_coefs[:, i], label=feature_names[i])
axes[1].set_xscale('log')
axes[1].set_title('L2 (Ridge) Regularization')
axes[1].set_xlabel('C (Inverse of Regularization Strength)')
axes[1].axhline(0, color='black', linestyle='--', linewidth=0.8)

handles, labels = axes[1].get_legend_handles_labels()
if len(labels) > 20:
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1.05, 0.5), title="Features", fontsize='small')
else:
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1.05, 0.5), title="Features")

plt.tight_layout(rect=[0, 0, 0.9, 1])
plt.savefig("regularization_path_plot.png", dpi=300, bbox_inches='tight')
print("\nPlot saved as 'regularization_path_plot.png'")
plt.show()