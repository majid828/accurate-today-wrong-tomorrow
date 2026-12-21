"""Model zoo for Phases 3-6: one PyTorch trainer for five model families.

    data.py     multi-site daily or hourly records, normalisation fitted on training data
    models.py   LSTM, causal Transformer, S4D state-space model, TCN and lagged MLP
    train.py    training (NSE loss, early stopping, weights every epoch) and prediction
    wrapper.py  a trained run with the stress-test interface of synthetic/ist.py
    sweep.py    the fixed learning-rate rule and the zoo's configurations
"""
