"""Reproduce R1 figures using localized balls and product residuation."""
from pathlib import Path
import json
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

SOURCE = Path(__file__).resolve()
OUT = SOURCE.parents[1] / 'figures'
DATA = np.array([[-1., 1.], [1., 0.], [1., 1.], [2., 2.]])
X = np.linspace(-2, 3, 501)
Y = np.linspace(-1, 3, 401)


def target(x, y):
    ax = np.exp(-np.abs(x[:, None] - DATA[:, 0]))
    by = np.exp(-2 * np.abs(y[:, None] - DATA[:, 1]))
    return np.minimum(1, ax @ by.T)


def centers(lo, hi, h):
    result = lo + h * np.arange(int(np.floor((hi-lo)/h)) + 1)
    if hi - result[-1] > 1e-10:
        result = np.r_[result, hi]
    else:
        result[-1] = hi
    return result


def model(h):
    cs, ds = centers(-2, 3, h), centers(-1, 3, h)
    a = np.clip(2 - np.abs(cs[:, None] - X) / h, 0, 1)
    b = np.clip(2 - np.abs(ds[:, None] - Y) / h, 0, 1)
    weights = target(cs, ds)
    result = np.ones((len(X), len(Y)))
    for i in range(len(cs)):
        aggregate = (weights[i, :, None] * b).max(axis=0)
        antecedent = a[i, :, None]
        # Product residuum: 1 when a <= b, otherwise b/a.
        clause = np.ones_like(result)
        np.divide(aggregate[None, :], antecedent, out=clause,
                  where=antecedent > aggregate[None, :])
        result = np.minimum(result, clause)
    assert np.all(a.max(axis=0) >= 1-1e-12)
    assert np.all(b.max(axis=0) >= 1-1e-12)
    assert np.all((result >= 0) & (result <= 1))
    return result, cs, ds


def panel(values, filename, label):
    fig, ax = plt.subplots(figsize=(5.4, 4.7), layout='constrained')
    artist = ax.contourf(X, Y, values.T, levels=np.linspace(0, 1, 26),
                         cmap='viridis', vmin=0, vmax=1)
    ax.set(xlabel='$x$', ylabel='$y$')
    fig.colorbar(artist, ax=ax, label=label, ticks=np.linspace(0, 1, 6))
    fig.savefig(OUT / filename, dpi=300)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    truth = target(X, Y)
    metrics = {}
    for h in (0.35, 0.1):
        prediction, cs, ds = model(h)
        error = np.abs(prediction - truth)
        metrics[str(h)] = dict(h=h, x_centers=len(cs), y_centers=len(ds),
                              grid_max_error=float(error.max()),
                              grid_mean_error=float(error.mean()))
        if h == 0.35:
            panel(truth, 'R1_target.png', '$R_1(x,y)$')
            panel(prediction, 'R1_approximation.png', r'$\widehat{R}_1(x,y)$')
            panel(error, 'R1_error.png', 'Absolute error')
        else:
            panel(prediction, 'RRules01R1.png', r'$\widehat{R}_1(x,y)$')
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    files = ['R1_target.png', 'R1_approximation.png', 'R1_error.png', 'RRules01R1.png']
    preview = Image.new('RGB', (1200, 560), 'white')
    draw = ImageDraw.Draw(preview)
    for i, name in enumerate(files[:3]):
        im = Image.open(OUT / name).convert('RGB')
        im.thumbnail((400, 500))
        preview.paste(im, (400*i, 30))
        draw.text((400*i+10, 10), name, fill='black')
    preview.save(OUT / 'preview.png')
    readme = '''Replacement images for the exponential target R1.
Domain: [-2,3] x [-1,3]. Data: (-1,1), (1,0), (1,1), (2,2).
Target: min(1, sum exp(-abs(x_k-x))*exp(-2*abs(y_k-y))).
Approximation: trapezoidal balls clip(2-distance/h,0,1), sampled
weights R1(c,d), product conjunction and product residuum.
R1_approximation.png and R1_error.png use h=0.35.
RRules01R1.png uses h=0.1. Center spacing equals h; endpoints included.
All panels use a fixed color scale [0,1], 300 dpi PNG, 1620 x 1410.
Copy the four PNG files into the original ../figures directory.
The original LaTeX includegraphics paths and equivalent HTML src paths
can remain unchanged. Other images (including all R2 images) are unaffected.
The existing captions must identify product implication and these balls;
the former numerical example using exponential antecedents does not apply.
Metrics are sampled on a 501 x 401 grid, not certified continuum suprema.
No prescribed epsilon is asserted for the two chosen h values.
Weights are sampled values, not asserted to be 4ft quantifier evaluations
on the trapezoidal balls.
'''
    (OUT / 'README.txt').write_text(readme, encoding='utf-8')
    with zipfile.ZipFile(OUT.parent / 'R1_product_figures.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name in files + ['generate_figures.py', 'metrics.json', 'README.txt']:
            path = SOURCE if name == SOURCE.name else OUT / name
            z.write(path, name)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
