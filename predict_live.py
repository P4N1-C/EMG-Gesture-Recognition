import joblib
import dsp_utils  # Your DSP library (filter, extract features)
import pandas as pd
import time
import warnings

# --- HARDWARE-SPECIFIC LIBRARY ---
# You would need to install this to run on a real sensor
# e.g., pip install pyserial
try:
    import serial
except ImportError:
    serial = None

# Suppress scikit-learn warnings
warnings.filterwarnings('ignore', category=UserWarning)

# --- 1. Define Constants ---
MODEL_FILENAME = 'gesture_model.pkl'
SENSOR_PORT = 'COM3'  # <<< IMPORTANT: You must change this to your sensor's port
BAUD_RATE = 9600      # <<< IMPORTANT: This must match your sensor's setting

# Authoritative gesture mapping shared with training and DSP pipeline
gesture_map = dsp_utils.GESTURE_MAP

# --- 2. Define Feature Names (to prevent warnings) ---
feature_names_list = dsp_utils.FEATURE_COLUMN_NAMES


def run_live_prediction(
    model_filename=MODEL_FILENAME,
    sensor_port=SENSOR_PORT,
    baud_rate=BAUD_RATE,
    serial_factory=None,
    max_predictions=None,
    connect_delay_sec=2.0,
):
    """
    Hardware-ready streaming inference prototype: connects to a serial EMG
    stream and performs causal streaming filtering (sosfilt with persistent
    state across samples/windows) before prediction. Provided for physical
    sensor integration; not validated against physical EMG hardware.
    """
    print(f"Loading trained model from '{model_filename}'...")
    try:
        model = joblib.load(model_filename)
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model file '{model_filename}' not found.")
        print("Please run 'train_model.py' first to create the model.")
        return

    if serial_factory is None:
        if serial is None:
            print("Error: 'pyserial' is not installed. Run 'pip install pyserial' to use live hardware.")
            return
        serial_factory = serial.Serial
        serial_exc = serial.SerialException
    else:
        serial_exc = getattr(serial, 'SerialException', OSError) if serial is not None else OSError

    print(f"Attempting to connect to sensor on {sensor_port} at {baud_rate} baud...")
    sensor_serial = None
    try:
        sensor_serial = serial_factory(sensor_port, baud_rate, timeout=1)
        if connect_delay_sec > 0:
            time.sleep(connect_delay_sec)
        print("Sensor connected successfully. Starting live predictions...")
        print("Press Ctrl+C to stop.")
    except serial_exc as e:
        print("\n--- SENSOR CONNECTION FAILED ---")
        print(f"Error: {e}")
        print(f"Could not open port '{sensor_port}'.")
        print("Please check the following:")
        print("  1. Is the sensor plugged in?")
        print("  2. Is 'SENSOR_PORT' set to the correct port (e.g., 'COM3', 'COM4', etc.)?")
        print("  3. Are you using the correct 'BAUD_RATE'?")
        return

    stream_processor = dsp_utils.StreamingEMGProcessor()
    predictions_emitted = []

    try:
        while max_predictions is None or len(predictions_emitted) < max_predictions:
            raw_line = sensor_serial.readline()
            if not raw_line:
                if max_predictions is not None:
                    break
                continue

            line = raw_line.decode('utf-8').strip() if isinstance(raw_line, (bytes, bytearray)) else str(raw_line).strip()
            if not line:
                continue

            try:
                raw_8_channels = [float(val) for val in line.split(',')]
                if len(raw_8_channels) != len(dsp_utils.EMG_CHANNELS):
                    print(
                        f"Warning: Received bad data (expected {len(dsp_utils.EMG_CHANNELS)} channels, "
                        f"got {len(raw_8_channels)})"
                    )
                    continue
            except ValueError:
                print(f"Warning: Could not parse data line: '{line}'")
                continue

            processed_features = stream_processor.process_sample(raw_8_channels)
            if processed_features is not None:
                features_df = pd.DataFrame([processed_features], columns=feature_names_list)
                prediction = model.predict(features_df)[0]
                predictions_emitted.append(int(prediction))
                print(f" PREDICTED GESTURE: {gesture_map.get(prediction, 'Unknown'):<30}", end="\r")

    except KeyboardInterrupt:
        print("\n--- Stopping live prediction ---")
    except Exception as e:
        print(f"\nAn error occurred during the loop: {e}")
    finally:
        if sensor_serial is not None and getattr(sensor_serial, 'is_open', False):
            sensor_serial.close()
            print("Sensor connection closed.")

    return predictions_emitted


if __name__ == "__main__":
    run_live_prediction()