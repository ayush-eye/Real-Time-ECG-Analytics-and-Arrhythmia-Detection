import wfdb
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from scipy.signal import resample

# Load trained model
model = load_model("ecg_model.h5")

# Parameters
RECORD_ID = "100"  # You can change this to another record like "101", "102", etc.
WINDOW_SIZE = 234  # Instead of 180 # Number of samples per input window for model
STEP_SIZE = 30     # Step between windows (for faster sliding)
LABELS = ['Normal', 'PVC', 'Other']

# Load ECG record (assumes files like 100.dat, 100.hea are in data/mitdb/)
record = wfdb.rdrecord(f"data/mitdb/{RECORD_ID}")
signal = record.p_signal[:, 0]  # Use first channel

# Preprocess function
def preprocess(signal_segment):
    # Resample to 180 if necessary
    if len(signal_segment) != WINDOW_SIZE:
        signal_segment = resample(signal_segment, WINDOW_SIZE)
    # Normalize
    signal_segment = (signal_segment - np.mean(signal_segment)) / np.std(signal_segment)
    return signal_segment.reshape(1, WINDOW_SIZE, 1)

# Real-time sliding window loop
i = 0
while i + WINDOW_SIZE < len(signal):
    segment = signal[i:i+WINDOW_SIZE]
    input_data = preprocess(segment)
    prediction = model.predict(input_data, verbose=0)
    predicted_label = LABELS[np.argmax(prediction)]

    # Print prediction
    print(f"Time: {i/360:.2f}s - Prediction: {predicted_label}")

    # Optional: plot the segment
    plt.clf()
    plt.plot(segment)
    plt.title(f"Prediction: {predicted_label}")
    plt.pause(0.05)

    i += STEP_SIZE

plt.show()
