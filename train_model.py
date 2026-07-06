import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
import dsp_utils
import warnings

warnings.filterwarnings('ignore')

# ===================================================================
# MAIN TRAINING & ANALYSIS FUNCTION
# ===================================================================

def run_training_and_analysis(raw_data_path, processed_data_path, model_path):
    """
    Full pipeline:
    1. Runs DSP on raw data.
    2. Trains a SMOTE-balanced RF model.
    3. Saves the model.
    4. Saves all analysis plots.
    """
    
    df_processed = dsp_utils.process_raw_data_file(raw_data_path)
    if df_processed is None:
        print("DSP processing failed. Exiting.")
        return
        
    df_processed.to_csv(processed_data_path, index=False)
    print(f"Successfully saved processed data to '{processed_data_path}'")

    print("\n--- [ML STEP] Starting Model Training & Analysis ---")
    X = df_processed.drop('gesture', axis=1)
    y = df_processed['gesture']
    
    # --- *** UPDATED GESTURE NAMES *** ---
    # Create the map of class numbers to real names
    gesture_map = {
        1: "Hand at Rest",
        2: "Hand Clenched (Fist)",
        3: "Wrist Flexion",
        4: "Wrist Extension",
        5: "Radial Deviations",
        6: "Ulnar Deviations",
        7: "Extended Palm"
    }
    # Get the names in the correct order for the report
    gesture_names = [gesture_map[i] for i in sorted(y.unique())]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    print(f"Original training set shape: {X_train.shape}")
    print("Applying SMOTE to balance the training data...")
    
    smallest_class_count = y_train.value_counts().min()
    smote_k_neighbors = max(1, smallest_class_count - 1)
    
    sm = SMOTE(random_state=42, k_neighbors=smote_k_neighbors)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print(f"Resampled training set shape: {X_train_res.shape}")
    
    print("\n--- Training Final Random Forest Model ---")
    model = RandomForestClassifier(
        n_estimators=100, 
        random_state=42, 
        n_jobs=-1 
    )
    model.fit(X_train_res, y_train_res)
    print("Model training complete.")
    
    joblib.dump(model, model_path)
    print(f"\n--- Model saved to '{model_path}' ---")
    
    print("\n--- Generating Analysis Reports and Plots ---")

    y_preds = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_preds)
    
    print("\n--- Model Accuracy Report (on 30% Test Set) ---")
    print(f"Accuracy: {accuracy:.4f} (or {accuracy*100:.2f}%)")
    print("\nClassification Report:")
    # The report will now use the real gesture names
    print(classification_report(y_test, y_preds, target_names=gesture_names))

    cm = confusion_matrix(y_test, y_preds)
    plt.figure(figsize=(12, 8)) # Made figure wider for long names
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=gesture_names, yticklabels=gesture_names)
    plt.title('Model Confusion Matrix (SMOTE-Balanced Training)')
    plt.ylabel('Actual Gesture')
    plt.xlabel('Predicted Gesture')
    plt.xticks(rotation=45, ha='right') # Rotate labels to prevent overlap
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('rf_confusion_matrix_smote.png')
    print("Saved plot to 'rf_confusion_matrix_smote.png'")
    plt.close()

    importances = model.feature_importances_
    feature_names = X.columns
    feat_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    
    top_15_features = feat_importance_df.head(15)
    
    print("\nTop 15 Most Important Features:")
    print(top_15_features)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(
        x='importance', 
        y='feature', 
        data=top_15_features, 
        palette='viridis'
    )
    plt.title('DSP Project: Top 15 Feature Importances')
    plt.xlabel('Importance Score')
    plt.ylabel('DSP Feature')
    plt.tight_layout()
    plt.savefig('feature_importance_plot.png')
    print("Saved plot to 'feature_importance_plot.png'")
    plt.close()

# ===================================================================
# MAIN EXECUTION
# ===================================================================

if __name__ == "__main__":
    
    RAW_DATA_FILEPATH = "EMG-data.csv"
    PROCESSED_DATA_FILEPATH = "features_dataset.csv"
    MODEL_FILENAME = "gesture_model.pkl"

    run_training_and_analysis(RAW_DATA_FILEPATH, PROCESSED_DATA_FILEPATH, MODEL_FILENAME)
    
    print("\n--- Training and Analysis Script Complete ---")