"""Re-evaluation of the feedforward neural network in this repository.

Reproduces the analyses in the manuscript "Neural Network vs Logistic Regression
for Diabetes Prediction in the Pima Indians Dataset":

  1. The saved network (diabetes_model_with_scaler.pth) on its original test set.
  2. The network retrained on 200 random 80:20 splits, and 50 times on the
     original split with different starting weights and data order.
  3. 10 repeats of stratified 10-fold cross-validation comparing the network,
     logistic regression and a random forest, with impossible zeros kept or
     replaced by the training-fold median.
  4. A leakage demonstration in which missing values are filled with medians
     calculated separately by outcome (not usable for new patients).
  5. The effect of entering a single value as zero for one person.

Usage (from the repository root):
  pip install -r evaluation/requirements-eval.txt
  python evaluation/evaluate.py --out evaluation/results.json
Requirements: numpy, pandas, scikit-learn, statsmodels, torch (see requirements-eval.txt).
Runs in a few minutes on 4 CPU cores (--jobs sets the number of processes).
Results are printed and written to a JSON file. Random seeds are fixed, but
small differences from the published numbers can occur across library
versions and hardware.
"""
import argparse, json, os, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import torch, torch.nn as nn
from scipy import stats
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
import statsmodels.api as sm

warnings.filterwarnings('ignore')
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
ZERO_COLS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
PRED = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI',
        'DiabetesPedigreeFunction', 'Age']


class FeedForwardNN(nn.Module):  # same architecture as app.py
    def __init__(self, input_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


def train_nn(Xtr, ytr, seed, epochs=50, lr=0.001, batch=32):
    """Original settings: Adam, lr 0.001, batch 32, 50 epochs, no early stopping."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = FeedForwardNN(Xtr.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    X = torch.tensor(Xtr, dtype=torch.float32)
    y = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            lossf(m(X[idx]), y[idx]).backward()
            opt.step()
    m.eval()
    return m


def nn_prob(m, X):
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(X, dtype=torch.float32))).squeeze(1).numpy()


def impute(train, test, how, y_all=None, idx_tr=None, idx_te=None):
    tr, te = train.copy(), test.copy()
    if how == 'corrected':  # median of the training fold
        for c in ZERO_COLS:
            med = tr.loc[tr[c] != 0, c].median()
            tr.loc[tr[c] == 0, c] = med
            te.loc[te[c] == 0, c] = med
    return tr, te


def leaky_fill(df):
    """Medians calculated separately by outcome, using the whole dataset. Leaks the outcome."""
    out = df.copy()
    for c in ZERO_COLS:
        for k in (0, 1):
            sel = out.Outcome == k
            med = out.loc[sel & (out[c] != 0), c].median()
            out.loc[sel & (out[c] == 0), c] = med
    return out


def calib(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    inter = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(slope), float(inter)


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    s, i = calib(y, p)
    return dict(auc=roc_auc_score(y, p), acc=(pred == y).mean(), sens=tp / (y == 1).sum(),
                spec=tn / (y == 0).sum(), brier=brier_score_loss(y, p), slope=s, intercept=i)


def thr_for_sens(y, p, target=0.8):
    """Highest threshold giving at least the target sensitivity in the training data."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1])


def corrected_ci(d, n_tr, n_te, alpha=0.05):
    """Corrected resampled t interval (Nadeau and Bengio)."""
    d = np.asarray(d); k = len(d)
    var = (1 / k + n_te / n_tr) * d.var(ddof=1)
    t = stats.t.ppf(1 - alpha / 2, k - 1)
    return float(d.mean()), float(d.mean() - t * np.sqrt(var)), float(d.mean() + t * np.sqrt(var))


def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def boot_auc_ci(y, p, B=2000, seed=1):
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5]).tolist()


def split_job(s):
    a1, b1, c1, d1 = train_test_split(_X, _y, test_size=0.2, random_state=s)
    scl = StandardScaler().fit(a1); m = train_nn(scl.transform(a1), c1, seed=s)
    p = nn_prob(m, scl.transform(b1))
    return ((p >= .5) == d1).mean(), roc_auc_score(d1, p)


def inner_oof(meth, A, ya, f):
    """Out-of-fold predictions from 5-fold cross-validation inside the training data."""
    from sklearn.model_selection import StratifiedKFold
    oof = np.zeros(len(ya))
    for j, (i1, i2) in enumerate(StratifiedKFold(5, shuffle=True, random_state=f).split(A, ya)):
        if meth == 'nn':
            oof[i2] = nn_prob(train_nn(A[i1], ya[i1], seed=10000 + 10 * f + j), A[i2])
        else:
            oof[i2] = LogisticRegression(C=1.0, max_iter=2000).fit(A[i1], ya[i1]).predict_proba(A[i2])[:, 1]
    return oof


def fold_job(arg):
    f, (itr, ite) = arg
    rows = []
    for version in ('kept', 'corrected', 'leaky'):
        src = _leaky if version == 'leaky' else _df
        tr, te = impute(src.iloc[itr][PRED], src.iloc[ite][PRED], version)
        s = StandardScaler().fit(tr); A, B = s.transform(tr), s.transform(te)
        ya, yb = _y[itr], _y[ite]
        m = train_nn(A, ya, seed=f)
        probs = {'nn': (nn_prob(m, A), nn_prob(m, B))}
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(A, ya)
        probs['lr'] = (lr.predict_proba(A)[:, 1], lr.predict_proba(B)[:, 1])
        rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=f, n_jobs=1).fit(A, ya)
        probs['rf'] = (rf.predict_proba(A)[:, 1], rf.predict_proba(B)[:, 1])
        if version == 'corrected':
            gi = PRED.index('Glucose')
            g = LogisticRegression(max_iter=2000).fit(A[:, [gi]], ya)
            probs['glucose'] = (g.predict_proba(A[:, [gi]])[:, 1], g.predict_proba(B[:, [gi]])[:, 1])
        for meth, (pa, pb) in probs.items():
            r = dict(fold=f, version=version, method=meth, n_tr=len(itr), n_te=len(ite), idx=ite.tolist(), p=pb.tolist(), **metrics(yb, pb))
            if meth in ('nn', 'lr') and version == 'corrected':
                t = thr_for_sens(ya, inner_oof(meth, A, ya, f))
                mm = metrics(yb, pb, thr=t)
                r.update(thr80=t, sens80=mm['sens'], spec80=mm['spec'])
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'diabetes.csv'))
    ap.add_argument('--model', default=os.path.join(HERE, '..', 'diabetes_model_with_scaler.pth'))
    ap.add_argument('--out', default='results.json')
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--splits', type=int, default=200)
    ap.add_argument('--seeds', type=int, default=50)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    df[PRED] = df[PRED].astype(float)
    X, y = df[PRED], df.Outcome.values
    R = {}

    # ---- Data ----
    z = (df[ZERO_COLS] == 0)
    R['data'] = dict(n=len(df), diabetes=int(y.sum()), any_zero=int(z.any(axis=1).sum()),
                     zeros={c: int(z[c].sum()) for c in ZERO_COLS},
                     medians={c: {str(k): float(df.loc[(df.Outcome == k) & ((df[c] != 0) if c in ZERO_COLS else True), c].median())
                                  for k in (0, 1)} for c in PRED})

    # ---- 1. Saved network on its original test set ----
    ck = torch.load(a.model, map_location='cpu', weights_only=False)
    net = FeedForwardNN(8); net.load_state_dict(ck['model_state_dict']); net.eval()
    sc = ck['scaler']
    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, random_state=42)
    pte, ptr = nn_prob(net, sc.transform(Xte)), nn_prob(net, sc.transform(Xtr))
    mt = metrics(yte, pte); k = int(((pte >= 0.5).astype(int) == yte).sum())
    R['saved_network'] = dict(n_test=len(yte), accuracy=mt['acc'], accuracy_ci=wilson(k, len(yte)),
                              auc=mt['auc'], auc_ci=boot_auc_ci(yte, pte), sensitivity=mt['sens'],
                              specificity=mt['spec'], all_negative_accuracy=float((yte == 0).mean()),
                              train_auc=roc_auc_score(ytr, ptr),
                              n_parameters=int(sum(p.numel() for p in net.parameters())))

    # ---- 2. Split and starting-weight variation (zeros kept, as in the original code) ----
    global _X, _y, _df, _leaky
    _X, _y, _df, _leaky = X.values, y, df, leaky_fill(df)
    with ProcessPoolExecutor(a.jobs) as ex:
        sp = list(ex.map(split_job, range(a.splits)))
    accs, aucs = [float(t[0]) for t in sp], [float(t[1]) for t in sp]
    R['random_splits'] = dict(n=a.splits, acc_min=min(accs), acc_max=max(accs), acc_mean=float(np.mean(accs)),
                              auc_min=min(aucs), auc_max=max(aucs), auc_mean=float(np.mean(aucs)), accs=accs, aucs=aucs)
    scl = StandardScaler().fit(Xtr); acc2 = []
    for s in range(a.seeds):
        m = train_nn(scl.transform(Xtr), ytr, seed=1000 + s)
        acc2.append(float(((nn_prob(m, scl.transform(Xte)) >= .5) == yte).mean()))
    R['starting_weights'] = dict(n=a.seeds, acc_min=min(acc2), acc_max=max(acc2))

    # ---- 3 and 4. Repeated cross-validation ----
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=a.repeats, random_state=2026)
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for rr in ex.map(fold_job, list(enumerate(cv.split(X, y)))) for r in rr]
    cvdf = pd.DataFrame(rows)
    n_tr, n_te = cvdf.n_tr.mean(), cvdf.n_te.mean()
    summ = {}
    for (v, meth), g in cvdf.groupby(['version', 'method']):
        d = {k: corrected_ci(g[k].values, n_tr, n_te) for k in ('auc', 'acc')}
        d.update({k: float(g[k].mean()) for k in ('sens', 'spec', 'brier')})
        for k in ('thr80', 'sens80', 'spec80'):
            if k in g and g[k].notna().any(): d[k] = float(g[k].mean())
        summ[f'{v}/{meth}'] = d
    for key, g in cvdf.groupby(['version', 'method']):
        sl, ic = [], []
        for rep_ in range(a.repeats):
            gg = g[(g.fold >= 10 * rep_) & (g.fold < 10 * rep_ + 10)]
            idx = np.concatenate(gg.idx.values); p = np.concatenate(gg.p.values)
            s_, i_ = calib(y[idx], p); sl.append(s_); ic.append(i_)
        # calibration slope and intercept on the pooled out-of-fold predictions of each repeat, averaged over repeats
        summ['/'.join(key)].update(slope=float(np.mean(sl)), intercept=float(np.mean(ic)))
    R['cross_validation'] = summ

    def diff(v1, m1, v2, m2, k):
        a_ = cvdf[(cvdf.version == v1) & (cvdf.method == m1)].set_index('fold')[k]
        b_ = cvdf[(cvdf.version == v2) & (cvdf.method == m2)].set_index('fold')[k]
        return corrected_ci((a_ - b_).values, n_tr, n_te)
    R['differences'] = {
        'auc_nn_minus_lr_corrected': diff('corrected', 'nn', 'corrected', 'lr', 'auc'),
        'acc_nn_minus_lr_corrected': diff('corrected', 'nn', 'corrected', 'lr', 'acc'),
        'auc_nn_minus_glucose_corrected': diff('corrected', 'nn', 'corrected', 'glucose', 'auc'),
        **{f'auc_corrected_minus_kept_{m}': diff('corrected', m, 'kept', m, 'auc') for m in ('nn', 'lr', 'rf')},
    }

    # ---- 5. One person entered with a zero ----
    med = {c: float(df.loc[df[c] != 0, c].median()) if c in ZERO_COLS else float(df[c].median()) for c in PRED}
    base = np.array([[med[c] for c in PRED]])
    one = {'median_woman': float(nn_prob(net, sc.transform(base))[0])}
    for c in ('Insulin', 'BMI'):
        x = base.copy(); x[0, PRED.index(c)] = 0
        one[f'{c}_entered_as_zero'] = float(nn_prob(net, sc.transform(x))[0])
    R['single_person'] = one

    json.dump(R, open(a.out, 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in R.items() if k != 'random_splits'}, indent=1, default=float))
    rs = R['random_splits']
    print('random splits: accuracy %.3f-%.3f, mean %.3f' % (rs['acc_min'], rs['acc_max'], rs['acc_mean']))


if __name__ == '__main__':
    main()
