import wfdb

# Load record and annotation from local path (no pb_dir needed)
record = wfdb.rdrecord('data/mitdb/100')
annotation = wfdb.rdann('data/mitdb/100', 'atr')

print("ECG Signal Shape:", record.p_signal.shape)
print("Sample Rate:", record.fs)
print("First 10 Beat Types:", annotation.symbol[:10])
