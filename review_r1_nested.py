"""
review_r1_nested.py

Nested cross-validation runs added for the IEEE Access revision (R1), binary
scheme with SMOTE inside the training folds. Two runs:

  --design main --search draw15
      The submitted protocol again (StratifiedGroupKFold on the episode
      identifier, seeds 42 to 44, the same 15 randomly drawn configurations
      per model as run_experiment.py), but with every per-fold metric and
      every out-of-fold prediction saved. The submitted run stored only fold
      means, so the corrected resampled t-test and the Bayesian correlated
      t-test could not be applied to the nested results (Reviewer 1,
      comment 2). It repeats the primary condition of Table 7.

  --design balanced --search exhaustive
      Confirmatory run for Reviewer 1, comments 1, 2 and 6. Every outer test
      fold contains both classes (the BalancedEpisodeSplit of
      revision_runs.py), and the inner search evaluates every configuration
      of every grid of models.py (6, 24, 56, 20, 60, 54 and 324
      configurations), so no classifier receives a smaller share of its
      search space than another. The same inner scores also give the choice
      that the 15-draw search would have made, so the effect of the search
      budget is isolated on identical folds.

Implementation notes (results are identical to scikit-learn's search):
  * Inner-fold selection uses macro-F1 of the predicted labels, as in
    pipeline.py. The SVM is fitted without Platt scaling inside the inner
    loop because predicted labels do not depend on it; the selected
    configuration is refitted with Platt scaling for the outer test fold.
  * For Random Forest and XGBoost, one fit with the largest number of trees
    gives the predictions of the smaller ensembles (the first k trees of a
    forest or boosting run with a fixed seed are the k-tree model). The
    function self_check() verifies this against direct fits.
  * Results are checkpointed per model and outer fold, so an interrupted run
    resumes where it stopped.

Usage (environment of requirements.txt):
    python review_r1_nested.py --design main --search draw15
    python review_r1_nested.py --design balanced --search exhaustive
    python review_r1_nested.py --self-check
Outputs: results/review_r1/nested_<design>_<search>/
"""
import argparse, itertools, json, os, sys, time, warnings
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
import config, features, models, target as tm, pipeline as pl, evaluate as ev
from sklearn.model_selection import (GroupKFold, StratifiedGroupKFold, ParameterGrid,
                                     ParameterSampler)
from sklearn.metrics import f1_score, confusion_matrix, matthews_corrcoef
from scipy import stats
from joblib import Parallel, delayed

SEED = config.RANDOM_SEED
FOLDS = config.N_OUTER_FOLDS
REPEATS = 3
MODELS = list(config.MODEL_NAMES)
N_DRAWS = 15
PREFIX_MODELS = {"RandomForest", "XGBoost"}


# ---------------------------------------------------------------- data
def load():
    df = pd.read_csv(config.SUBSAMPLE_CSV)
    X_df, cols = features.build_features(df)
    assert (X_df.index.values == np.arange(len(df))).all()
    d = df.loc[X_df.index].reset_index(drop=True)
    return X_df.values, np.asarray(tm.get_target(d, "binary")), d["episode_id"].values, d["Fault"].values, cols


class BalancedEpisodeSplit:
    """Identical to revision_runs.BalancedEpisodeSplit: episode-grouped K-fold
    with at least one no-fault episode in every test fold (2, 2, 1, 1, 1)."""

    def __init__(self, n_splits, seed):
        self.k, self.seed = n_splits, seed

    def split(self, X, yv, groups):
        rng = np.random.default_rng(self.seed)
        eps = pd.Series(yv).groupby(groups).first()
        nf = rng.permutation(eps.index[eps.values == 0].values)
        fe = rng.permutation(eps.index[eps.values == 1].values)
        fold_of = {}
        for i, e in enumerate(nf): fold_of[e] = i % self.k
        n_nf = np.bincount([fold_of[e] for e in nf], minlength=self.k)
        order = list(np.argsort(n_nf, kind="stable"))
        for i, e in enumerate(fe): fold_of[e] = order[i % self.k]
        fid = np.array([fold_of[e] for e in groups])
        for k in range(self.k):
            yield np.where(fid != k)[0], np.where(fid == k)[0]


def outer_splits(design, X, y, g):
    out = []
    for r in range(REPEATS):
        cv = (StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + r)
              if design == "main" else BalancedEpisodeSplit(FOLDS, SEED + r))
        out += [(r, f, tr, te) for f, (tr, te) in enumerate(cv.split(X, y, g))]
    return out


# ------------------------------------------------------- search spaces
def drawn_configs(model):
    """The configurations RandomizedSearchCV(n_iter=15, random_state=42) draws
    for this model, in its order (all of them when the grid is smaller)."""
    return list(ParameterSampler(models.get_param_grid(model), n_iter=N_DRAWS, random_state=SEED))


def all_configs(model):
    return list(ParameterGrid(models.get_param_grid(model)))


def key(cfg):
    return json.dumps({k: str(v) for k, v in sorted(cfg.items())})


def base_key(cfg):
    return json.dumps({k: str(v) for k, v in sorted(cfg.items()) if k != "clf__n_estimators"})


# ---------------------------------------------------------- inner loop
def _prefix_predict(model, clf, Xv, k):
    if model == "XGBoost":
        return clf.predict(Xv, iteration_range=(0, k))
    proba = np.zeros((Xv.shape[0], len(clf.classes_)))
    for tree in clf.estimators_[:k]:
        proba += tree.predict_proba(Xv)
    return clf.classes_[np.argmax(proba / k, axis=1)]


def inner_scores(model, cfgs, Xtr, ytr, gtr):
    """Mean inner-fold macro-F1 of every configuration in cfgs."""
    n_groups = len(np.unique(gtr))
    inner = GroupKFold(n_splits=max(2, min(config.N_INNER_FOLDS, n_groups)))
    splits = list(inner.split(Xtr, ytr, gtr))
    sc = np.zeros((len(cfgs), len(splits)))
    if model in PREFIX_MODELS:
        groups = {}
        for i, c in enumerate(cfgs): groups.setdefault(base_key(c), []).append(i)
        for idxs in groups.values():
            kmax = max(cfgs[i]["clf__n_estimators"] for i in idxs)
            p = dict(cfgs[idxs[0]]); p["clf__n_estimators"] = kmax
            for s, (a, b) in enumerate(splits):
                pipe = pl.build_pipeline(model, True, SEED); pipe.set_params(**p)
                pipe.fit(Xtr[a], ytr[a]); clf = pipe.named_steps["clf"]
                for i in idxs:
                    pred = _prefix_predict(model, clf, Xtr[b], cfgs[i]["clf__n_estimators"])
                    sc[i, s] = f1_score(ytr[b], pred, average="macro")
    else:
        for i, c in enumerate(cfgs):
            for s, (a, b) in enumerate(splits):
                pipe = pl.build_pipeline(model, True, SEED); pipe.set_params(**c)
                if model == "SVM": pipe.set_params(clf__probability=False)
                pipe.fit(Xtr[a], ytr[a])
                sc[i, s] = f1_score(ytr[b], pipe.predict(Xtr[b]), average="macro")
    return sc.mean(axis=1)


def outer_eval(model, cfg, X, y, tr, te):
    pipe = pl.build_pipeline(model, True, SEED); pipe.set_params(**cfg)
    pipe.fit(X[tr], y[tr])
    pred = pipe.predict(X[te]); score = pipe.predict_proba(X[te])
    met = ev.fold_metrics(y[te], pred, score, n_classes=2)
    met = {k: (None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)) for k, v in met.items()}
    return met, pred.astype(np.int8), score[:, 1].astype(np.float32)


def run_task(out, design, search, model, r, f, tr, te, X, y, g):
    ck = os.path.join(out, "ckpt", f"{model}_r{r}_f{f}.npz")
    if os.path.exists(ck):
        return
    t = time.time()
    drawn = drawn_configs(model)
    cfgs = all_configs(model) if search == "exhaustive" else drawn
    sc = inner_scores(model, cfgs, X[tr], y[tr], g[tr])
    best = cfgs[int(np.argmax(sc))]                       # first maximum, as in scikit-learn
    res = {"model": model, "repeat": r, "fold": f, "n_train": int(len(tr)), "n_test": int(len(te)),
           "two_class": bool(len(np.unique(y[te])) == 2), "n_configs": len(cfgs),
           "inner_scores": {key(c): float(s) for c, s in zip(cfgs, sc)}}
    met, pred, score = outer_eval(model, best, X, y, tr, te)
    res["selected"] = {"params": {k: str(v) for k, v in best.items()}, "inner_f1_macro": float(sc.max()), **met}
    arrays = {"test_idx": te, "pred": pred, "score": score}
    if search == "exhaustive":
        lut = {key(c): s for c, s in zip(cfgs, sc)}
        dsc = np.array([lut[key(c)] for c in drawn]); dbest = drawn[int(np.argmax(dsc))]
        if key(dbest) == key(best):
            met_d, pred_d, score_d = met, pred, score
        else:
            met_d, pred_d, score_d = outer_eval(model, dbest, X, y, tr, te)
        res["draw15"] = {"params": {k: str(v) for k, v in dbest.items()}, "inner_f1_macro": float(dsc.max()),
                         "same_as_exhaustive": key(dbest) == key(best), **met_d}
        arrays.update(pred_draw15=pred_d, score_draw15=score_d)
    res["seconds"] = round(time.time() - t, 1)
    np.savez_compressed(ck + ".tmp.npz", **arrays); os.replace(ck + ".tmp.npz", ck)
    json.dump(res, open(ck.replace(".npz", ".json"), "w"), indent=1)
    print(f"[{time.strftime('%H:%M:%S')}] {design}/{search} {model} r{r} f{f} acc={met['accuracy']:.3f} "
          f"({res['seconds']:.0f}s)", flush=True)


# ------------------------------------------------------------ analysis
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i])); adj[i] = run
    return adj


def pairwise_tests(per_fold, names):
    """Wilcoxon signed-rank, corrected resampled t-test (Nadeau and Bengio) and
    Bayesian correlated t-test (ROPE 0.01), all on the same per-fold values.
    Same formulas as revision_runs.pairwise_tests."""
    res = {}
    for metric in ("accuracy", "mcc"):
        rows = []
        for a, b in itertools.combinations(names, 2):
            da = np.array([f[metric] for f in per_fold[a]]); db = np.array([f[metric] for f in per_fold[b]])
            diff = da - db; k = len(diff)
            ntr = np.mean([f["n_train"] for f in per_fold[a]]); nte = np.mean([f["n_test"] for f in per_fold[a]])
            s2 = diff.var(ddof=1); mean = diff.mean()
            if s2 == 0:
                p_nb = 1.0 if mean == 0 else 0.0
                pl_, pe, pr_ = (0.0, 1.0, 0.0) if abs(mean) <= 0.01 else ((1.0, 0.0, 0.0) if mean < 0 else (0.0, 0.0, 1.0))
            else:
                t_nb = mean / np.sqrt((1 / k + nte / ntr) * s2)
                p_nb = float(2 * stats.t.sf(abs(t_nb), k - 1))
                rho = nte / (nte + ntr)
                post = stats.t(df=k - 1, loc=mean, scale=np.sqrt((1 / k + rho / (1 - rho)) * s2))
                pl_, pr_ = float(post.cdf(-0.01)), float(post.sf(0.01)); pe = 1 - pl_ - pr_
            try: p_w = float(stats.wilcoxon(da, db).pvalue)
            except ValueError: p_w = 1.0
            rows.append({"a": a, "b": b, "mean_diff": float(mean), "n_folds": int(k),
                         "n_nonzero_diffs": int(np.sum(diff != 0)),
                         "rank_biserial": ev.matched_pairs_rank_biserial(da, db),
                         "p_wilcoxon": p_w, "p_corrected_t": p_nb,
                         "P_a_better": pr_, "P_equivalent": pe, "P_b_better": pl_})
        for kk, src in (("p_wilcoxon_holm", "p_wilcoxon"), ("p_corrected_t_holm", "p_corrected_t")):
            for r_, adj in zip(rows, holm([r_[src] for r_ in rows])): r_[kk] = adj
        res[metric] = rows
    return res


def pooled_metrics(y, pred_rep):
    yt = np.tile(y, pred_rep.shape[0]); yp = pred_rep.ravel()
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp), "accuracy": float((tp + tn) / len(yt)),
            "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)), "mcc": float(matthews_corrcoef(yt, yp))}


def collect(out, design, search, X, y, g):
    sp = outer_splits(design, X, y, g)
    variants = ["selected"] + (["draw15"] if search == "exhaustive" else [])
    per_fold = {v: {m: [] for m in MODELS} for v in variants}
    preds = {v: {m: np.full((REPEATS, len(y)), -1, dtype=np.int8) for m in MODELS} for v in variants}
    scores = {v: {m: np.full((REPEATS, len(y)), np.nan, dtype=np.float32) for m in MODELS} for v in variants}
    chosen = {m: [] for m in MODELS}
    for m in MODELS:
        for (r, f, tr, te) in sp:
            j = json.load(open(os.path.join(out, "ckpt", f"{m}_r{r}_f{f}.json")))
            a = np.load(os.path.join(out, "ckpt", f"{m}_r{r}_f{f}.npz"))
            assert (a["test_idx"] == te).all()
            for v in variants:
                row = {k: j[v][k] for k in ("accuracy", "precision", "recall", "f1", "mcc", "auc_roc")}
                row.update(repeat=r, fold=f, n_train=j["n_train"], n_test=j["n_test"], two_class=j["two_class"],
                           params=j[v]["params"])
                per_fold[v][m].append(row)
                preds[v][m][r, te] = a["pred" if v == "selected" else "pred_draw15"]
                scores[v][m][r, te] = a["score" if v == "selected" else "score_draw15"]
            chosen[m].append(j["selected"]["params"])
    summary = {}
    for v in variants:
        summary[v] = {}
        for m in MODELS:
            s = {}
            for k in ("accuracy", "precision", "recall", "f1", "mcc", "auc_roc"):
                vals = np.array([np.nan if x[k] is None else x[k] for x in per_fold[v][m]], float)
                s[k + "_mean"] = float(np.nanmean(vals)); s[k + "_sd"] = float(np.nanstd(vals))
                s[k + "_n"] = int(np.sum(~np.isnan(vals)))
            s["pooled"] = pooled_metrics(y, preds[v][m])
            summary[v][m] = s
    tests = {v: pairwise_tests(per_fold[v], MODELS) for v in variants}
    json.dump(per_fold, open(os.path.join(out, "per_fold.json"), "w"), indent=1)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    json.dump(tests, open(os.path.join(out, "pairwise_tests.json"), "w"), indent=1)
    json.dump(chosen, open(os.path.join(out, "selected_hyperparameters.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out, "oof_predictions.npz"), y=y, episode_id=g,
                        **{f"{v}__{m}": preds[v][m] for v in variants for m in MODELS},
                        **{f"score_{v}__{m}": scores[v][m] for v in variants for m in MODELS})
    L = [f"NESTED RUN: design={design}, search={search}, binary scheme, SMOTE in training folds, 15 outer folds", ""]
    for v in variants:
        L.append(f"Variant: {v}" + (" (the configuration chosen by the search named above)" if v == "selected"
                                     else " (the choice the submitted 15-draw search makes on the same inner scores)"))
        L.append(f"  {'Model':18s} {'Acc':>13s} {'Prec':>13s} {'Rec':>13s} {'F1':>13s} {'MCC':>13s} {'AUC':>13s} | pAcc  pMCC")
        for m in MODELS:
            s = summary[v][m]
            L.append(f"  {m:18s} " + " ".join(f"{s[k+'_mean']:.3f}+-{s[k+'_sd']:.3f} " for k in
                     ("accuracy", "precision", "recall", "f1", "mcc", "auc_roc")) +
                     f"| {s['pooled']['accuracy']:.3f} {s['pooled']['mcc']:.3f}")
        for metric in ("accuracy", "mcc"):
            w = [f"{r_['a']} vs {r_['b']} (adj p {r_['p_wilcoxon_holm']:.3f})" for r_ in tests[v][metric] if r_["p_wilcoxon_holm"] < .05]
            t = [f"{r_['a']} vs {r_['b']} (adj p {r_['p_corrected_t_holm']:.3f})" for r_ in tests[v][metric] if r_["p_corrected_t_holm"] < .05]
            L.append(f"  {metric}: Wilcoxon + Holm significant: {'; '.join(w) if w else 'none'}")
            L.append(f"  {metric}: corrected t-test + Holm significant: {'; '.join(t) if t else 'none'}")
            L.append(f"  {metric}: smallest unadjusted corrected-t p = {min(r_['p_corrected_t'] for r_ in tests[v][metric]):.3f}")
        L.append("")
    open(os.path.join(out, "SUMMARY.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def self_check():
    """Verify the two implementation shortcuts against direct fits."""
    X, y, g, code, cols = load()
    r, f, tr, te = outer_splits("balanced", X, y, g)[0]
    a, b = next(GroupKFold(3).split(X[tr], y[tr], g[tr]))
    Xa, ya, Xb = X[tr][a], y[tr][a], X[tr][b]
    ok = True
    for model, p, ks in (("RandomForest", {"clf__max_depth": 8, "clf__min_samples_leaf": 5, "clf__max_features": "sqrt"}, (100, 200)),
                         ("XGBoost", {"clf__max_depth": 6, "clf__learning_rate": 0.1, "clf__subsample": 0.7, "clf__colsample_bytree": 0.85}, (100, 300))):
        kmax = 300 if model == "RandomForest" else 500
        big = pl.build_pipeline(model, True, SEED); big.set_params(**p, clf__n_estimators=kmax); big.fit(Xa, ya)
        for k in ks:
            small = pl.build_pipeline(model, True, SEED); small.set_params(**p, clf__n_estimators=k); small.fit(Xa, ya)
            same = bool((small.predict(Xb) == _prefix_predict(model, big.named_steps["clf"], Xb, k)).all())
            print(f"{model}: first {k} of {kmax} trees give the {k}-tree model's predictions: {same}"); ok &= same
    c = {"clf__C": 10, "clf__gamma": "scale"}
    p1 = pl.build_pipeline("SVM", True, SEED); p1.set_params(**c); p1.fit(Xa, ya)
    p0 = pl.build_pipeline("SVM", True, SEED); p0.set_params(**c, clf__probability=False); p0.fit(Xa, ya)
    same = bool((p1.predict(Xb) == p0.predict(Xb)).all()); ok &= same
    print(f"SVM: predicted labels identical with and without Platt scaling: {same}")
    print("SELF-CHECK", "PASSED" if ok else "FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=["main", "balanced"]); ap.add_argument("--search", choices=["draw15", "exhaustive"])
    ap.add_argument("--self-check", action="store_true"); ap.add_argument("--jobs", type=int, default=int(os.environ.get("REVISION_JOBS", "2")))
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    if a.self_check:
        return self_check()
    X, y, g, code, cols = load()
    out = os.path.join(config.RESULTS_DIR, os.environ.get("REVIEW_R1_DIR", "review_r1"), f"nested_{a.design}_{a.search}")
    os.makedirs(os.path.join(out, "ckpt"), exist_ok=True)
    sp = outer_splits(a.design, X, y, g)
    order = ["XGBoost", "RandomForest", "MLP", "SVM", "kNN", "DecisionTree", "LogisticRegression"]
    todo = [m for m in order if m in a.models.split(",")]
    tasks = [(m, r, f, tr, te) for (r, f, tr, te) in sp for m in todo]
    t0 = time.time()
    Parallel(n_jobs=a.jobs)(delayed(run_task)(out, a.design, a.search, m, r, f, tr, te, X, y, g) for (m, r, f, tr, te) in tasks)
    print(f"All tasks done in {(time.time()-t0)/60:.1f} min", flush=True)
    if set(a.models.split(",")) == set(MODELS):
        collect(out, a.design, a.search, X, y, g)


if __name__ == "__main__":
    main()
