import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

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

unique_values_in_y = y.unique()

if len(unique_values_in_y) > 2:
    print("ERROR: target variable has more than two unique values.")
    exit()

X = pd.get_dummies(X, drop_first=True, dtype=float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

feature_names = X_train.columns

C_values = np.logspace(-3, 2, 20)
l1_coefs = []
l2_coefs = []

for c in C_values:
    model = LogisticRegression(penalty='l1', C=c, solver='liblinear', max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    l1_coefs.append(model.coef_[0])

for c in C_values:
    model = LogisticRegression(penalty='l2', C=c, solver='liblinear', max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    l2_coefs.append(model.coef_[0])

l1_coefs = np.array(l1_coefs)
l2_coefs = np.array(l2_coefs)

zeroed_out_first = []
for i in range(l1_coefs.shape[1]):
    idx = np.where(l1_coefs[:, i] != 0)[0]
    if len(idx) > 0:
        zeroed_out_first.append((feature_names[i], C_values[idx[0]]))
    else:
        zeroed_out_first.append((feature_names[i], np.inf))

zeroed_out_first.sort(key=lambda x: x[1], reverse=True)

fig, axes = plt.subplots(1, 2, sharey=True)
fig.suptitle('Regularization Path for Logistic Regression Coefficients', fontsize=16)

for i in range(l1_coefs.shape[1]):
    axes[0].plot(C_values, l1_coefs[:, i])
axes[0].set_xscale('log')
axes[0].set_title('L1 Regularization')
axes[0].set_xlabel('C')
axes[0].set_ylabel('Coefficient')

for i in range(l2_coefs.shape[1]):
    axes[1].plot(C_values, l2_coefs[:, i])
axes[1].set_xscale('log')
axes[1].set_title('L2 Regularization')
axes[1].set_xlabel('C')

plt.tight_layout()
plt.savefig("regularization_path_plot.png", dpi=300, bbox_inches='tight')
plt.show()