"""Leave one anatomical correspondence out. Output distances are in native BMCR millimetres."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

def read_points(path):
    markup = json.loads(path.read_text())['markups'][0]
    assert markup['coordinateUnits'] == 'mm'
    points = {p['label']: p['position'] for p in markup['controlPoints']}
    assert len(points) == len(markup['controlPoints'])
    return points, markup['coordinateSystem']

def predict(moving, fixed, point):
    # Moving coordinates lie in the H&E plane. Fit scaled orthogonal axes in 3D.
    x = moving - moving.mean(axis=0)
    y = fixed - fixed.mean(axis=0)
    u, singular, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    assert singular[-1] > 0
    return (point - moving.mean(axis=0)) @ (u @ vt) * singular.sum() / (x*x).sum() + fixed.mean(axis=0)

if __name__ == '__main__':
    writer = csv.writer(sys.stdout)
    writer.writerow(['sample','landmark','held_out_error_mm'])
    for folder in map(Path,sys.argv[1:]):
        m, ms = read_points(folder/'move-landmarks.mrk.json')
        f, fs = read_points(folder/'bmcr_backlit_ref_STD-landmarks.mrk.json')
        assert fs == ms and m.keys() == f.keys()
        names = sorted(m)
        moving3 = np.array([m[n] for n in names])
        assert np.ptp(moving3[:,2]) < 1e-6
        moving = moving3[:,:2]
        fixed = np.array([f[n] for n in names])
        for i,name in enumerate(names):
            mask = np.arange(len(names)) != i
            estimate = predict(moving[mask], fixed[mask], moving[i])
            writer.writerow([folder.parent.name,name,np.linalg.norm(estimate-fixed[i])])
