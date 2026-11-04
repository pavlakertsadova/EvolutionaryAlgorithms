"""COBYLA (multi-start), GA and CMA-ES behind one interface:
    optimize(fitness, bounds, budget, seed, boundary="wrap") -> dict
fitness(x) is MAXIMIZED (expected cut). The search runs in normalized [0,1]^d.
boundary: "wrap" (periodic) or "clip" (cut off at the bound)."""
import random

import numpy as np
from deap import base, creator, tools
from scipy.optimize import minimize


class BudgetExceeded(Exception):
    pass


class Fitness:
    """Call counter + history of the best value."""

    def __init__(self, f, bounds, budget, boundary):
        self.f, self.b, self.budget, self.boundary = f, np.asarray(bounds, float), budget, boundary
        self.evals, self.best, self.best_x, self.history = 0, -np.inf, None, []

    def fix(self, u):
        u = np.asarray(u, float)
        return np.mod(u, 1.0) if self.boundary == "wrap" else np.clip(u, 0.0, 1.0)

    def __call__(self, u):
        if self.evals >= self.budget:
            raise BudgetExceeded
        u = self.fix(u)
        x = self.b[:, 0] + u * (self.b[:, 1] - self.b[:, 0])
        v = float(self.f(x))
        self.evals += 1
        if v > self.best:
            self.best, self.best_x = v, x
        self.history.append(self.best)
        return v

    def result(self):
        return dict(best_x=self.best_x, best_value=self.best, evals=self.evals, history=self.history)


# ---------------- COBYLA multi-start ----------------
def cobyla(fitness, bounds, budget, seed, boundary="wrap", restarts=5):
    rng = np.random.default_rng(seed)
    F = Fitness(fitness, bounds, budget, boundary)
    d = len(bounds)
    # COBYLA needs at least d + 2 evaluations for one meaningful start.
    per = max(budget // restarts, d + 2)
    # maxiter enforces the limit: an exception must not be raised inside the callback,
    # because the Fortran COBYLA in SciPy < 1.16 aborts the whole Python process.
    # A start that converges early leaves budget, so restarts continue until it is spent.
    while budget - F.evals >= d + 2:
        minimize(lambda u: -F(u), rng.random(d), method="COBYLA",
                 options=dict(rhobeg=0.2, maxiter=min(per, budget - F.evals), tol=1e-6))
    while F.evals < budget:
        F(rng.random(d))
    return F.result()


# ---------------- real-coded GA (DEAP) ----------------
if not hasattr(creator, "QaoaFitness"):
    creator.create("QaoaFitness", base.Fitness, weights=(1.0,))
    creator.create("QaoaIndividual", list, fitness=creator.QaoaFitness)


def ga(fitness, bounds, budget, seed, boundary="wrap", pop=20, k=3, alpha=0.5,
       sigma=0.1, elite=2, pc=0.9):
    random.seed(seed)  # DEAP uses the global random generator
    rng = np.random.default_rng(seed)
    F = Fitness(fitness, bounds, budget, boundary)
    d = len(bounds)
    toolbox = base.Toolbox()
    toolbox.register("select", tools.selTournament, k=2, tournsize=k)
    toolbox.register("mate", tools.cxBlend, alpha=alpha)  # BLX-alpha
    toolbox.register("mutate", tools.mutGaussian, mu=0.0, sigma=sigma, indpb=1.0 / d)

    def evaluate(individual):
        individual.fitness.values = (F(individual),)

    try:
        P = [creator.QaoaIndividual(u) for u in rng.random((pop, d)).tolist()]
        for individual in P:
            evaluate(individual)
        while True:
            # elites keep their fitness and are not evaluated again
            new = [toolbox.clone(x) for x in tools.selBest(P, elite)]
            while len(new) < pop:
                a, b = map(toolbox.clone, toolbox.select(P))
                if random.random() < pc:
                    toolbox.mate(a, b)  # both children follow BLX-alpha; one is kept
                toolbox.mutate(a)
                a[:] = F.fix(a).tolist()
                del a.fitness.values
                new.append(a)
            P = new
            for individual in P[elite:]:
                evaluate(individual)
    except BudgetExceeded:
        pass
    return F.result()


# ---------------- CMA-ES ----------------
class _MiniCMA:
    """Fallback CMA-ES (Hansen, tutorial) in case the `cma` package is not installed."""

    def __init__(self, x0, sigma, popsize, rng):
        n = len(x0)
        self.n, self.rng = n, rng
        self.lam = popsize
        self.mu = popsize // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / (self.w ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.m, self.sigma = np.array(x0, float), sigma
        self.C, self.pc, self.ps = np.eye(n), np.zeros(n), np.zeros(n)
        self.B, self.D, self.gen = np.eye(n), np.ones(n), 0

    def ask(self):
        self.z = self.rng.standard_normal((self.lam, self.n))
        self.y = (self.z * self.D) @ self.B.T
        return self.m + self.sigma * self.y

    def tell(self, f):  # f is minimized
        idx = np.argsort(f)[:self.mu]
        yw = self.w @ self.y[idx]
        self.m = self.m + self.sigma * yw
        Cinvsqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (Cinvsqrt @ yw)
        self.gen += 1
        hs = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chiN < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hs * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        Y = self.y[idx]
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * np.outer(self.pc, self.pc)
                  + self.cmu * (Y.T * self.w) @ Y)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))
        self.sigma = min(self.sigma, 2.0)
        self.C = (self.C + self.C.T) / 2
        D2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(D2, 1e-20))


def cmaes(fitness, bounds, budget, seed, boundary="wrap", sigma0=0.3, popsize=None):
    rng = np.random.default_rng(seed)
    F = Fitness(fitness, bounds, budget, boundary)
    d = len(bounds)
    lam = popsize or 4 + int(3 * np.log(d))
    x0 = rng.random(d)
    try:
        try:
            import cma
        except ImportError:
            cma = None
        if cma is not None:
            es = cma.CMAEvolutionStrategy(x0, sigma0, dict(popsize=lam, seed=seed + 1, verbose=-9))
            while True:
                X = es.ask()
                es.tell(X, [-F(u) for u in X])
        else:
            es = _MiniCMA(x0, sigma0, lam, rng)
            while True:
                X = es.ask()
                es.tell(np.array([-F(u) for u in X]))
    except BudgetExceeded:
        pass
    return F.result()


OPTIMIZERS = {"cobyla": cobyla, "ga": ga, "cmaes": cmaes}


def optimize(algo, fitness, bounds, budget, seed, boundary="wrap", **kw):
    return OPTIMIZERS[algo](fitness, bounds, budget, seed, boundary, **kw)
