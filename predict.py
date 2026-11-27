#!/usr/bin/env python3
"""Logistic-regression model on vol / range / liquidity features; weights in model.json."""
import argparse, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from feats import load_info, build

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True); ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None); ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    M = json.load(open(os.path.join(HERE, 'model.json')))
    info = load_info(a.historical_info)
    info = info[info['date'] <= a.date]
    f = build(info)
    day = f[f['date'] == a.date].copy()
    z = np.full(len(day), M['intercept'])
    for c in M['features']:
        v = day[c].astype(float).fillna(M['median'][c]).values
        z += M['coef'][c] * (v - M['mean'][c]) / M['scale'][c]
    p = 1 / (1 + np.exp(-z))
    day['prediction'] = p >= M['threshold']
    os.makedirs(a.out_dir, exist_ok=True)
    day[['name', 'prediction']].to_csv(os.path.join(a.out_dir, a.date + '.predictions.csv'), index=False)

if __name__ == '__main__':
    main()

