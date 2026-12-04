"""Origin-free three-image Patterson superpositions for small-molecule P1 starts."""
import numpy as np
from scipy.ndimage import maximum_filter

from oak.core import OakData, optimal_grid_shape


def minimum_seeds(data: OakData, trials: int) -> np.ndarray:
    if data.sg.number != 1:
        raise ValueError("Patterson superposition requires P1 observations")
    shape = optimal_grid_shape(data.cell, data.sg, data.d_min, 3.0)
    h = data.hkl[data.train_mask]
    e = data.e_pxrd[data.train_mask]
    lattice = np.zeros(shape, dtype=np.float32)
    lattice[tuple(h.T)] = lattice[tuple(-h.T)] = e**2 - 1
    pat = np.fft.ifftn(lattice).real
    pat /= max(float(pat.std()), 1e-12)
    sites = np.argwhere(pat == maximum_filter(pat, size=3, mode="wrap"))
    size = np.array(shape)
    orth = np.array(data.cell.orth.mat.tolist())
    def distance(delta):
        frac = delta / size
        return np.linalg.norm((frac - np.rint(frac)) @ orth.T, axis=-1)
    signed = (sites + size//2) % size - size//2
    x, y, z = signed.T
    unique = (x > 0) | ((x == 0) & (y > 0)) | ((x == 0) & (y == 0) & (z > 0))
    vectors = sites[unique & (distance(sites) > 1.1)]
    axes = (0, 1, 2)
    seeds = []
    for v in vectors[np.argsort(-pat[tuple(vectors.T)])[:max(4, (trials+3)//4)]]:
        pair = np.minimum(pat, np.roll(pat, v, axes))
        eligible = sites[(distance(sites) > 1.1) & (distance(sites-v) > 1.1)]
        for w in eligible[np.argsort(-pair[tuple(eligible.T)])[:4]]:
            triple = np.minimum(pair, np.roll(pat, w, axes)).clip(min=0)
            seeds.append(np.fft.fftn(triple**2).conj()[tuple(data.hkl.T)])
    if not seeds:
        raise ValueError("Too few distinct Patterson peaks for a three-image superposition")
    return np.asarray(seeds[:trials], dtype=np.complex64)
