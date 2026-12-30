"""Portable array handling shared by the dataset reader and the inference package."""
import hashlib

import numpy as np


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def zscore(raw, info, kind="input"):
    mean, std = np.asarray(info[kind+"_scaler"], dtype=np.float32)
    return (raw-mean)/std
