"""Float64 CPU objectives, exact count aggregation, and policy metrics."""
import numpy as np
from scipy.special import expit, logsumexp
from scipy.optimize import minimize

REWARDS = {
    'multi': np.array([2., 0., 2., 2., 0., 0.]),
    'single': np.array([2., 0., 0., 0., 0., 0.]),
    'graded': np.array([2., 0., 1.7, 1.3, .6, -1.]),
}
EDGES = np.array([(i, j) for i in range(6) for j in range(i+1, 6)])
WIN, LOSE = np.where(~np.eye(6, dtype=bool))
WIN_ONEHOT, LOSE_ONEHOT = np.eye(6)[WIN], np.eye(6)[LOSE]

def features(kind='coupled', rho=.9, a=2., normalized=True):
    f = np.eye(6, dtype=np.float64)
    if kind != 'independent':
        f[1, :2] = [rho*a, a*np.sqrt(1-rho*rho)]
    if kind == 'low':
        f = f[:, :2]
        f[2:] = [[1,1],[-1,1],[1,-1],[-1,-1]]
    if normalized:
        f = f * np.sqrt(6)/np.linalg.norm(f)
    return f

def reference(reward, good_mass=None):
    if good_mass is None:
        return np.full(6, 1/6, dtype=np.float64)
    good = reward >= 1.3
    return np.where(good, good_mass/good.sum(), (1-good_mass)/(~good).sum())

def edge_set(coverage):
    if coverage == 'single':
        return np.array([[0,1]])
    if coverage == 'exclude2':
        return EDGES[(EDGES != 2).all(axis=1)]
    if coverage == 'full':
        return EDGES.copy()
    raise ValueError(coverage)

def sample_counts(reward, coverage, flip, seed, equal=False, deterministic=False):
    counts = np.zeros((6,6), dtype=np.int64)
    if deterministic:
        counts[0,1] = 1
        return counts
    rng = np.random.default_rng(seed)
    edges = edge_set(coverage)
    pairs = np.repeat(edges, 32, axis=0) if equal else edges[rng.integers(len(edges), size=512)]
    labels = rng.random(len(pairs)) < expit(reward[pairs[:,0]]-reward[pairs[:,1]])
    labels ^= rng.random(len(pairs)) < flip
    winners = np.where(labels, pairs[:,0], pairs[:,1])
    losers = np.where(labels, pairs[:,1], pairs[:,0])
    np.add.at(counts, (winners,losers), 1)
    return counts

def policy(theta, f, ref):
    logits = np.asarray(theta, dtype=np.float64) @ f.T + np.log(ref)
    lp = logits - logsumexp(logits, axis=-1, keepdims=True)
    return lp, np.exp(lp)

def objective_grad(theta, f, ref, weights, beta=1., lam=0., shift=1.):
    """Each batch row has a normalized distribution over 30 ordered outcomes."""
    lp, p = policy(theta, f, ref)
    q = lp-np.log(ref)
    z = beta*(q[:,WIN]-shift*q[:,LOSE])
    weighted = weights*expit(-z)
    loss = (weights*np.logaddexp(0., -z)).sum(axis=1)
    gz = beta*(weighted @ (shift*LOSE_ONEHOT-WIN_ONEHOT))
    gz -= gz.sum(axis=1, keepdims=True)*p
    if lam:
        win_mass = weights @ WIN_ONEHOT
        loss -= lam*(win_mass*lp).sum(axis=1)
        gz += lam*(p-win_mass)
    return loss, gz @ f

def train(f, ref, counts, beta=1., lam=0., shift=1., lr=.01, steps=2000, log_every=20):
    counts = np.asarray(counts)
    if counts.ndim == 2:
        counts = counts[None]
    weights = counts[:, WIN, LOSE].astype(np.float64)
    weights /= weights.sum(axis=1, keepdims=True)
    theta = np.zeros((len(counts), f.shape[1]), dtype=np.float64)
    times = list(range(0,steps+1,log_every))
    if times[-1] != steps:
        times.append(steps)
    hist, losses = [], []
    for step in range(steps+1):
        loss, grad = objective_grad(theta,f,ref,weights,beta,lam,shift)
        if step in times:
            hist.append(policy(theta,f,ref)[1])
            losses.append(loss)
        if step < steps:
            theta -= lr*grad
        if not np.isfinite(theta).all():
            raise FloatingPointError(f'Nonfinite update at {step}')
    return np.array(times), np.stack(hist,axis=1), np.stack(losses,axis=1), theta

def metrics(p, reward, ref, beta=1.):
    lp = np.log(p)
    q = lp-np.log(ref)
    kl = (p*q).sum(axis=-1)
    value = p @ reward
    zstar = logsumexp(np.log(ref)+reward/beta)
    diff = beta*(q[...,EDGES[:,0]]-q[...,EDGES[:,1]])
    bt = expit(reward[EDGES[:,0]]-reward[EDGES[:,1]])
    ce = (np.logaddexp(0.,diff)-bt*diff).mean(axis=-1)
    out = dict(reward=value,good_mass=p[...,reward>=1.3].sum(axis=-1),
               probe_margin=beta*(q[...,0]-q[...,1]),kl=kl,
               entropy=-(p*lp).sum(axis=-1),bt_ce=ce,
               objective=value-beta*kl,ideal_gap=beta*zstar-value+beta*kl)
    out.update({f'p{i}':p[...,i] for i in range(6)})
    return out

def geometry_record(f, reward, ref, beta=1.):
    design = np.column_stack([f,np.ones(6)])
    residual = np.linalg.norm(design @ np.linalg.lstsq(design,reward/beta,rcond=None)[0]-reward/beta)
    def obj(t):
        lp,p = policy(t,f,ref)
        score = reward-beta*(lp-np.log(ref))
        value = p @ reward-beta*(p*(lp-np.log(ref))).sum()
        grad = ((p*(score-p@score)) @ f)
        return -value,-grad
    rng = np.random.default_rng(887)
    starts = [np.zeros(f.shape[1])]+list(rng.normal(size=(15,f.shape[1]))*3)
    opts = [minimize(obj,x,jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':2000}) for x in starts]
    best = min(opts,key=lambda x:x.fun)
    return dict(rank=int(np.linalg.matrix_rank(f)),condition_number=float(np.linalg.cond(f)),
                frobenius=float(np.linalg.norm(f)),representability_residual=float(residual),
                best_found_objective=float(-best.fun),best_found_grad_norm=float(np.linalg.norm(best.jac)),
                starts=len(starts),successful_starts=sum(bool(x.success) for x in opts),
                best_found_only=True)
