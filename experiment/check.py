"""Cross-check all training regimes using separate likelihoods and SciPy BFGS."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from experiment import DATA, SCENARIOS, HORIZONS, unpack, cox, logit


def estimate(loss, dimension):
    fit = minimize(loss, np.zeros(dimension), method='BFGS', jac=True,
                   options={'gtol': 1e-10})
    # A line search can stop at machine precision before gtol is reached.
    if not np.all(np.isfinite(fit.x)) or np.linalg.norm(fit.jac) >= 1e-7:
        raise ArithmeticError(fit.message)
    return fit.x


def reference_cox(x, t, c, xt, horizons):
    """Build the risk sets explicitly, independently of the cumulative-sum code."""
    d = np.minimum(t, c)
    days, n = np.unique(t[t <= c], return_counts=True)
    mask = (d[None, :] >= days[:, None]).astype(float)
    obs = x[t <= c].sum(axis=0)

    def loss(b):
        w = np.exp(x @ b)
        risk = mask @ w
        grad = (n / risk) @ mask @ (x * w[:, None]) - obs
        return float((n @ np.log(risk) - obs @ b) / len(t)), grad / len(t)

    beta = estimate(loss, 2)
    baseline = n / (mask @ np.exp(x @ beta))
    return [1-np.exp(-baseline[days <= h].sum()*np.exp(xt @ beta)) for h in horizons]


def reference_logit(x, t, c, xt, horizon):
    a = np.column_stack((np.ones(len(t)), x))[c >= horizon]
    y = (t[c >= horizon] <= horizon).astype(float)

    def loss(b):
        q = a @ b
        return np.mean(np.logaddexp(0, q)-q*y), a.T @ (expit(q)-y)/len(q)

    beta = estimate(loss, 3)
    return expit(beta[0]+xt @ beta[1:])


def error(fitted, expected):
    np.testing.assert_allclose(fitted, expected, rtol=0, atol=1e-6)
    return float(np.max(np.abs(np.asarray(fitted)-np.asarray(expected))))


def main():
    with np.load(DATA/'subscriptions.npz', allow_pickle=False) as pack:
        rows, seeds = pack['rows'], pack['seeds']
    deviations = []
    for seed in [42, 1000, 1250, 1500, 1750, 1999]:
        batch = rows[np.flatnonzero(seeds == seed).item()]
        for scenario in SCENARIOS:
            x, t, c, xt, _ = unpack(batch, scenario)
            actual = cox(x, t, c, xt, HORIZONS)
            expected = reference_cox(x, t, c, xt, HORIZONS)
            deviations.append(error(actual, expected))
            for h in HORIZONS:
                deviations.append(error(logit(x, t, c, xt, h),
                                        reference_logit(x, t, c, xt, h)))
                stop = np.minimum(c, h)
                for keep in [np.ones(len(c), dtype=bool), c >= h]:
                    args = x[keep], t[keep], stop[keep], xt, [h]
                    deviations.append(error(cox(*args), reference_cox(*args)))
    print('Compared 57,600 probabilities. Largest absolute difference:', max(deviations))


if __name__ == '__main__':
    main()
