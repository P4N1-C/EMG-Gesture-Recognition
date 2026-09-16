import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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
    1. Loads raw data and splits by subject/recording before filtering and windowing.
    2. Runs DSP independently on train and test splits to prevent window-overlap leakage.
    3. Trains a SMOTE-balanced RF model.
    4. Saves the model.
    5. Saves all analysis plots.
    """

    df_raw = dsp_utils.load_raw_data(raw_data_path)
    if df_raw is None:
        print("Failed to load raw data. Exiting.")
        return

    df_train_raw, df_test_raw, split_info = dsp_utils.split_raw_data(
        df_raw, test_size=0.3, random_state=42
    )
    group_col = split_info['group_col']
    print(
        f"--- [SPLIT STEP] Mode: {split_info['mode']}-wise split "
        f"(column={group_col!r}, train_groups={len(split_info['train_groups'])}, "
        f"test_groups={len(split_info['test_groups'])}) ---"
    )

    print("Running DSP on training split...")
    df_train = dsp_utils.process_raw_dataframe(df_train_raw, group_col=group_col)
    print("Running DSP on test split...")
    df_test = dsp_utils.process_raw_dataframe(df_test_raw, group_col=group_col)

    if df_train.empty or df_test.empty:
        print("DSP processing produced an empty train or test split. Exiting.")
        return

    df_processed = pd.concat([df_train, df_test], ignore_index=True)
    df_processed.to_csv(processed_data_path, index=False)
    print(f"Successfully saved processed data to '{processed_data_path}'")

    print("\n--- [ML STEP] Starting Model Training & Analysis ---")
    X_train = df_train.drop('gesture', axis=1)
    y_train = df_train['gesture']
    X_test = df_test.drop('gesture', axis=1)
    y_test = df_test['gesture']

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
    present_classes = sorted(set(y_train.unique()) | set(y_test.unique()))
    gesture_names = [gesture_map.get(i, f"Gesture {i}") for i in present_classes]

    print(f"Original training set shape: {X_train.shape}")
    print(f"Held-out test set shape: {X_test.shape}")

    smallest_class_count = y_train.value_counts().min()
    if smallest_class_count >= 2 and y_train.value_counts().nunique() > 1:
        print("Applying SMOTE to balance the training data...")
        smote_k_neighbors = min(5, smallest_class_count - 1)
        sm = SMOTE(random_state=42, k_neighbors=smote_k_neighbors)
        X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
        print(f"Resampled training set shape: {X_train_res.shape}")
    else:
        print("Skipping SMOTE (already balanced or minority class has < 2 samples).")
        X_train_res, y_train_res = X_train, y_train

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

    print(f"\n--- Model Accuracy Report (on {split_info['mode']}-held-out Test Set) ---")
    print(f"Accuracy: {accuracy:.4f} (or {accuracy*100:.2f}%)")
    print("\nClassification Report:")
    # The report will now use the real gesture names
    print(
        classification_report(
            y_test,
            y_preds,
            labels=present_classes,
            target_names=gesture_names,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_test, y_preds, labels=present_classes)
    plt.figure(figsize=(12, 8))  # Made figure wider for long names
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=gesture_names,
        yticklabels=gesture_names,
    )
    plt.title('Model Confusion Matrix (SMOTE-Balanced Training)')
    plt.ylabel('Actual Gesture')
    plt.xlabel('Predicted Gesture')
    plt.xticks(rotation=45, ha='right')  # Rotate labels to prevent overlap
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('rf_confusion_matrix_smote.png')
    print("Saved plot to 'rf_confusion_matrix_smote.png'")
    plt.close()

    importances = model.feature_importances_
    feature_names = X_train.columns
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
