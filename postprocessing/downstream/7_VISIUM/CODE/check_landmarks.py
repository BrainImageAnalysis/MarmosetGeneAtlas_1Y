"""Leave one anatomical correspondence out. Output distances are in native BMCR millimetres.

usage: python check_landmarks.py <registration folder> [<registration folder> ...]

Each folder holds the two 3D Slicer landmark files of a Visium -> BMCR registration, with the same labels:
move-landmarks.mrk.json (Visium image; all landmarks in one plane) and bmcr_backlit_ref_STD-landmarks.mrk.json (BMCR).
For each landmark, a similarity transform is fitted to the other landmark pairs, the held-out Visium landmark is mapped
with it, and its distance from the held-out BMCR landmark is reported.
Output: CSV on standard output with the columns sample (name of the folder that contains the registration folder),
landmark, held_out_error_mm. No other script of this folder calls it or reads its output.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

def read_points(path):
    """Read a 3D Slicer markups file (coordinates in mm): ({label: position}, coordinate system). Labels are unique."""
    markup = json.loads(path.read_text())['markups'][0]
    assert markup['coordinateUnits'] == 'mm'
    points = {p['label']: p['position'] for p in markup['controlPoints']}
    assert len(points) == len(markup['controlPoints'])
    return points, markup['coordinateSystem']

def predict(moving, fixed, point):
    """Least-squares similarity from the moving points (N,2) to the fixed points (N,3): two orthogonal axes with one
    scale, and a translation. Returns the 3D position that it gives for `point` (2,)."""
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
