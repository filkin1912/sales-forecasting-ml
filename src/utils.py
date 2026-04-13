import torch


def normalize(X):
    mean = X.mean(dim=0)
    std = X.std(dim=0)
    return (X - mean) / std, mean, std


def apply_normalization(x, mean, std):
    return (x - mean) / std
