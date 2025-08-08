import pandas as pd
from sdv.single_table import CTGANSynthesizer
from sdv.evaluation.single_table import evaluate_quality
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report

# --- 1. Load the Real Data ---

print("[INFO] Loading the real Heart Disease dataset...")
try:
    real_data = pd.read_csv('heart_disease.csv')
except FileNotFoundError:
    print("[ERROR] 'heart_disease.csv' not found. Please download it from Kaggle.")
    exit()

print("Real data overview:")
print(real_data.head())
print(f"Shape of real data: {real_data.shape}")

# --- 2. Train the Synthetic Data Generator (CTGAN) ---

print("\n[INFO] Training the CTGAN synthesizer... This may take a few minutes.")

synthesizer = CTGANSynthesizer(
    primary_key='id', # Optional: specify a primary key if one exists
    epochs=300,       # Number of training epochs
    verbose=True
)
synthesizer.fit(real_data)

# Save the trained model for future use
synthesizer.save('my_synthesizer.pkl')
print("[INFO] Synthesizer model saved as 'my_synthesizer.pkl'.")


# --- 3. Generate Synthetic Data ---

print("\n[INFO] Generating synthetic data...")
synthetic_data = synthesizer.sample(num_rows=len(real_data))
print("Synthetic data overview:")
print(synthetic_data.head())
print(f"Shape of synthetic data: {synthetic_data.shape}")

# --- 4. Evaluate Statistical Similarity ---

print("\n[INFO] Evaluating the statistical quality of the synthetic data...")
quality_report = evaluate_quality(
    real_data,
    synthetic_data
)

print("\n--- Statistical Quality Report ---")
quality_report.get_details('Quality Score')


# --- 5. Evaluate Machine Learning Efficacy ---

print("\n[INFO] Evaluating Machine Learning Efficiency...")
print("Goal: Does a model trained on SYNTHETIC data perform well on REAL test data?")

# Define the feature and target columns
target = 'target'
features = real_data.drop(columns=target).columns

# Split the REAL data into training and testing sets
X_real_train, X_real_test, y_real_train, y_real_test = train_test_split(
    real_data[features], real_data[target], test_size=0.2, random_state=42
)

# Prepare the SYNTHETIC data
X_synthetic_train = synthetic_data[features]
y_synthetic_train = synthetic_data[target]

# a) Train a model on the REAL data
print("\nTraining model on REAL data...")
model_on_real = RandomForestClassifier(random_state=42)
model_on_real.fit(X_real_train, y_real_train)

# b) Train a model on the SYNTHETIC data
print("Training model on SYNTHETIC data...")
model_on_synthetic = RandomForestClassifier(random_state=42)
model_on_synthetic.fit(X_synthetic_train, y_synthetic_train)

# Evaluate BOTH models on the REAL test set
print("\n--- Evaluating models on REAL test data ---")
real_model_preds = model_on_real.predict(X_real_test)
synthetic_model_preds = model_on_synthetic.predict(X_real_test)

f1_real = f1_score(y_real_test, real_model_preds)
f1_synthetic = f1_score(y_real_test, synthetic_model_preds)

print("\n--- Machine Learning Efficacy Report ---")
print(f"F1 Score (Model trained on REAL data):     {f1_real:.4f}")
print(f"F1 Score (Model trained on SYNTHETIC data): {f1_synthetic:.4f}")
print("-" * 40)
score_diff = (f1_real - f1_synthetic) / f1_real * 100
print(f"Performance difference: {score_diff:.2f}%")
print("A smaller difference indicates higher quality synthetic data.")