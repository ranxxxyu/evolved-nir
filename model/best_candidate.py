"""R3 multiscale_local: repair, register or smooth, then average kernel ridges on local slope/curvature.

Views are Gaussian derivatives (slope, curvature) at several widths; they remove the baseline, and row
normalisation removes scatter gain.  Local corrections share one compact weight matrix H per task, with
H H' = C (C + rho I)^-1 for a training covariance C:
  spike   residual of a channel given all others, confirmed by the local third difference;
  slip    generalised least squares shift along the spectrum's own slope;
  noise   Wiener smoothing, only for spectra rougher than the training range.
Each model sees matching training spectra: as measured, registered with held-out slips, or noisy (two
levels, picked by roughness).
"""
import numpy as np
from scipy.linalg import eigh, inv
from scipy.ndimage import correlate1d, gaussian_filter1d

NOISES, COPIES = (0.003, 0.01), 3  # noise sd of the noisy models (fraction of the training sd), copies
CLEAN = (((2.0, 2), (4.0, 1), (4.0, 2)), (10.0, 30.0), 10.0 ** np.arange(-7.0, -1.0))
NOISY = (((3.0, 1), (3.0, 2)), (5.0, 20.0), (3e-4,))  # (sigma, order), RBF lengths, ridges
POWER = 5.0                     # member weight = (inner-fold MSE) ** -POWER
EDGE = 5                        # channels ignored at both ends by the slip and roughness estimates
THIRD = np.array([1.0, -6.0, 15.0, -20.0, 15.0, -6.0, 1.0]) / -20.0


def rows(Z):
    Z = Z - Z.mean(axis=1, keepdims=True)
    return Z / np.sqrt(np.einsum("ij,ij->i", Z, Z)[:, None] / Z.shape[1] + 1e-300)


def roughness(X):
    """White-noise sd implied by the third differences of the interior channels."""
    X = X[:, EDGE:-EDGE]
    T = X[:, 3:] - 3.0 * (X[:, 2:-1] - X[:, 1:-2]) - X[:, :-3]
    return np.sqrt(np.einsum("ij,ij->i", T, T) / (20.0 * T.shape[1]))


def slope(X):
    g = np.empty_like(X)
    g[:, 1:-1] = 0.5 * (X[:, 2:] - X[:, :-2])
    g[:, 0], g[:, -1] = X[:, 1] - X[:, 0], X[:, -1] - X[:, -2]
    return g


def inner_folds(y):
    if FIT_META:
        return [np.asarray(f["val_idx"]) for f in FIT_META["inner_folds"]]
    rank = np.argsort(np.argsort(y, kind="stable")) % 5
    return [np.flatnonzero(rank == k) for k in range(5)]


def view(X, s):
    """Row-normalised slope or curvature at one width, edges trimmed."""
    return rows(correlate1d(X, s["kernel"], axis=1, mode="nearest")[:, s["edge"]:-s["edge"]:s["step"]])


def distance(A, B):
    return np.maximum((A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1) - 2.0 * A @ B.T, 0.0)


def kernel(d, length):
    return length * length * np.exp(d / (-2.0 * length * length)) + 100.0


def ensemble(X, y, folds, config):
    """Kernel ridges over all views, lengths and ridges, averaged by exact inner-fold error."""
    specs, lengths, ridges = config
    views, total, eye = [], 0.0, np.eye(len(y))
    for sigma, order in specs:
        sigma = min(sigma, X.shape[1] / 12.0)
        r = int(4.0 * sigma + 0.5)
        impulse = gaussian_filter1d(np.eye(1, 2 * r + 1, r), sigma, axis=1, order=order, mode="constant")
        edge, step = int(np.ceil(1.5 * sigma)), max(1, int(sigma / 2))
        s = {"kernel": impulse[0, ::-1].copy(), "edge": edge, "step": step}
        F = view(X, s)
        m, sd = F.mean(axis=0), F.std(axis=0)
        scale = sd + 0.05 * np.sqrt((sd * sd).mean()) + 1e-300
        F = (F - m) / scale
        c, U = eigh(F @ F.T)
        axes = U[:, -30:] / np.sqrt(np.maximum(c[-30:], 1e-9 * c[-1]))
        V = F.T @ axes / np.sqrt(c.sum() / len(F))
        A, V = F @ V, V / scale[:, None]
        d, duals = distance(A, A), []
        for length in lengths:
            K, dual = kernel(d, length), 0.0
            for lam in ridges:
                G = inv(K + lam * len(y) * eye, check_finite=False)
                a = G @ y
                held_out = [np.linalg.solve(G[np.ix_(v, v)], a[v]) for v in folds]
                w = (np.mean(np.concatenate(held_out) ** 2) + 1e-12) ** -POWER
                dual, total = dual + w * a, total + w
            duals.append(dual)
        views.append({**s, "m": m @ V, "V": V, "A": A, "duals": duals, "lengths": lengths})
    for s in views:
        s["duals"] = [a / total for a in s["duals"]]
    return views


def evaluate(X, views):
    out = np.zeros(len(X))
    for s in views:
        d = distance(view(X, s) @ s["V"] - s["m"], s["A"])
        for length, a in zip(s["lengths"], s["duals"]):
            out += kernel(d, length) @ a
    return out


def smoother(R, rho):
    """H with H H' = C (C + rho I)^-1 for C = R'R."""
    if len(R) > R.shape[1]:
        R = np.linalg.qr(R, mode="r")
    c, E = eigh(R @ R.T)
    return R.T @ (E / np.sqrt(np.maximum(c, 0.0) + rho))


def project(D, H):
    """D H H' in the precision of the stored weights (single, except for the ill-conditioned slip)."""
    return (D.astype(H.dtype) @ H) @ H.T


def resample(X, d):
    """Undo a wavelength slip of d channels: cubic Hermite inside, linear beyond the ends."""
    p, r, g = X.shape[1], np.arange(len(X))[:, None], slope(X)
    raw = np.arange(p) - d[:, None]
    x = np.clip(raw, 0.0, p - 1.0)
    i = np.minimum(x.astype(int), p - 2)
    f, a, b, u, v = x - i, X[r, i], X[r, i + 1], g[r, i], g[r, i + 1]
    a = a + (raw - x) * np.where(f > 0.5, v, u)
    quad, cubic = 3.0 * (b - a) - 2.0 * u - v, 2.0 * (a - b) + u + v
    return a + f * (u + f * (quad + f * cubic))


def slip(Z, c, Q):
    """Shift in channels of each normalised spectrum, two Gauss-Newton steps."""
    d, Y, inside = np.zeros(len(Z)), Z, slice(EDGE, -EDGE)
    for step in range(2):
        Y = resample(Z, d) if step else Z
        g = slope(Y)[:, inside]
        w = g - project(g, Q)
        move = np.einsum("ij,ij->i", w, (Y - c)[:, inside]) / (np.einsum("ij,ij->i", w, g) + 1e-300)
        d = np.clip(d + move, -3.0, 3.0)
    return d


def channel_residual(X, m, H, diag):
    D = X - m
    return (D - project(D, H)) / diag


def spike_model(X, sd):
    """Covariance of chemistry, drift, gain and slope; returns mean, H and residual leverage."""
    t, m, root = np.linspace(-1.0, 1.0, X.shape[1]), X.mean(axis=0), np.sqrt(len(X))
    drift = 0.03 * sd * np.stack([np.ones_like(t), t, t * t - 1.0 / 3.0])
    H = smoother(np.vstack([(X - m) / root, drift, 0.05 * m, slope(X) / root]), (3e-4 * sd) ** 2)
    return m, H.astype(np.float32), 1.0 - (H * H).sum(axis=1)


def slip_model(Z):
    t, c = np.linspace(-1.0, 1.0, Z.shape[1]), Z.mean(axis=0)
    drift = 0.03 * np.stack([np.ones_like(t), t, t * t - 1.0 / 3.0])
    return c, smoother(np.vstack([(Z - c) / np.sqrt(len(Z)), drift])[:, EDGE:-EDGE], 1e-8)


def noisy_model(X, y, folds, noise, rng):
    """Wiener weights and ensemble for spectra with white noise of the given sd."""
    Z, n = rows(X), len(X)
    c = Z.mean(axis=0)
    W = smoother((Z - c) / np.sqrt(n), noise ** 2 * np.mean(1.0 / X.var(axis=1))).astype(np.float32)
    noisy = rows(np.vstack([X + noise * rng.normal(size=X.shape) for _ in range(COPIES)]))
    copies = [np.concatenate([v + n * k for k in range(COPIES)]) for v in folds]
    return {"W": W, "views": ensemble(c + project(noisy - c, W), np.tile(y, COPIES), copies, NOISY)}


def fit(X_train, y_train):
    X, rng = np.asarray(X_train, dtype=np.float64), np.random.default_rng(7)
    n, sd, folds, Z = len(X), X.std(), inner_folds(y_train), rows(X)
    resid, slips = np.zeros_like(X), np.zeros(n)
    for v in folds:                                 # held-out calibration of both corrections
        resid[v] = np.abs(channel_residual(X[v], *spike_model(np.delete(X, v, axis=0), sd)))
        slips[v] = slip(Z[v], *slip_model(np.delete(Z, v, axis=0)))
    (m, H, diag), (c, Q) = spike_model(X, sd), slip_model(Z)
    my, sy = float(y_train.mean()), float(y_train.std() + 1e-300)
    y, rough, low, high = (y_train - my) / sy, roughness(X).max(), NOISES[0] * sd, NOISES[1] * sd
    first = max(np.sqrt(rough * low), 1.25 * rough)
    return {
        "m": m, "H": H, "diag": diag, "c": c, "Q": Q, "my": my, "sy": sy, "sd": Z.std(axis=0),
        "spike": np.maximum(2.0 * np.quantile(resid, 0.99, axis=0), 0.003 * sd),
        "slip": float(min(0.5, 3.0 * np.sqrt(np.mean(slips ** 2)))),
        "rough": np.array([first, max(first, np.sqrt(low * high))]),
        "clean": ensemble(Z, y, folds, CLEAN),
        "slipped": ensemble(resample(Z, slips), y, folds, CLEAN),
        "noisy": [noisy_model(X, y, folds, noise, rng) for noise in (low, high)],
    }


def despike(X, s):
    X, r = np.array(X, dtype=np.float64), np.arange(len(X))
    for _ in range(3):
        a = channel_residual(X, s["m"], s["H"], s["diag"])
        size = np.abs(a)
        if not (size > s["spike"]).any():
            break
        local = correlate1d(X, THIRD, axis=1, mode="mirror")
        ok = (size > s["spike"]) & (np.abs(local - a) < 0.8 * size)
        j = np.where(ok, size * np.sqrt(s["diag"]), -1.0).argmax(axis=1)
        X[r, j] -= np.where(ok[r, j], a[r, j], 0.0)
    return X


def predict(X_test, state):
    X, c, out = despike(X_test, state), state["c"], np.zeros(len(X_test))
    Z, level = rows(X), np.searchsorted(state["rough"], roughness(X))   # 0 = clean
    d = slip(Z, c, state["Q"])
    moved = (level == 0) & (np.abs(d) > state["slip"])
    still = (level == 0) & ~moved
    if still.any():
        out[still] = evaluate(Z[still], state["clean"])
    if moved.any():
        out[moved] = evaluate(resample(Z[moved], d[moved]), state["slipped"])
    for k, model in enumerate(state["noisy"], start=1):
        i = level == k
        if i.any():
            out[i] = evaluate(c + project(Z[i] - c, model["W"]), model["views"])
    return state["my"] + state["sy"] * out


def explain_bands(state):
    """Three separate windows where a smooth bump of +-0.1 sd moves the mean spectrum's prediction most."""
    p = len(state["c"])
    lo, hi = (850.0, 1050.0) if p == 100 else (750.0, 1550.0)
    wl, h, k, out = np.linspace(lo, hi, p), max(1, p // 20), np.arange(p), []
    bumps = 0.1 * np.exp(-0.5 * ((k - k[:, None]) / h) ** 2) * state["sd"]
    up, down = (evaluate(state["c"] + sign * bumps, state["clean"]) for sign in (1.0, -1.0))
    score = np.abs(up - down) * state["sy"]
    for _ in range(3):
        j = int(score.argmax())
        a, b = max(0, j - h), min(p - 1, j + h)
        out.append({"start_nm": float(wl[a]), "end_nm": float(wl[b]), "weight": float(score[j]),
                    "note": "local slope/curvature sensitivity"})
        score[max(0, j - 2 * h):j + 2 * h + 1] = -1.0
    return out
