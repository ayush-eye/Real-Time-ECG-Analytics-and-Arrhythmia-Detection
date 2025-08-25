import os
import wfdb
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

# ----------- LOAD ECG DATA ----------
print("Loading ECG data...")
record = wfdb.rdrecord('data/mitdb/100')  # Adjust path if needed
annotation = wfdb.rdann('data/mitdb/100', 'atr')

signal = record.p_signal[:, 0]  # use MLII lead
r_peaks = annotation.sample
symbols = annotation.symbol

# ----------- EXTRACT BEATS ----------
print("Extracting beats...")
window_before = 90
window_after = 144
beat_length = window_before + window_after

beats = []
beat_labels = []

for i, r in enumerate(r_peaks):
    if r - window_before >= 0 and r + window_after < len(signal):
        beat = signal[r - window_before : r + window_after]
        beats.append(beat)
        beat_labels.append(symbols[i])

# ----------- MAP TO AAMI CLASSES ----------
print("Mapping beat labels to AAMI classes...")
aami_mapping = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q', '|': 'Q'
}

classes = [aami_mapping.get(l, 'Q') for l in beat_labels]

# ----------- FILTER INVALID CLASSES ----------
X = np.array(beats)
y = np.array(classes)

valid_indices = y != 'Q'
X = X[valid_indices]
y = y[valid_indices]

# ----------- NORMALIZE ----------
print("Normalizing beats...")
X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)

# ----------- ENCODE LABELS ----------
print("Encoding labels...")
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_onehot = to_categorical(y_encoded)

# ----------- TRAIN/TEST SPLIT ----------
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42
)

X_train = X_train[..., np.newaxis]  # shape: (samples, 234, 1)
X_test = X_test[..., np.newaxis]

# ----------- DEFINE CNN ----------
print("Building model...")
model = Sequential([
    Conv1D(32, kernel_size=5, activation='relu', input_shape=(beat_length, 1)),
    MaxPooling1D(pool_size=2),
    Conv1D(64, kernel_size=5, activation='relu'),
    MaxPooling1D(pool_size=2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(y_onehot.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ----------- TRAIN ----------
print("Training model...")
model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test))

# ----------- EVALUATE ----------
loss, accuracy = model.evaluate(X_test, y_test)
print(f"✅ Test Accuracy: {accuracy:.4f}")


model.save('ecg_model.h5')
