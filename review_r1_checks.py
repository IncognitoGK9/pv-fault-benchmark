"""
review_r1_checks.py

Supporting analyses for the IEEE Access revision (R1). Fixed modal
hyperparameters (results/most_common_hyperparameters.json, paper Table 5),
SMOTE inside the training folds, three repeats of five folds, as in
revision_runs.py. Run review_r1_nested.py first: sections C3 and C4 read its
saved predictions.

  C1  Classifiers without any windowed feature (Reviewer 1, comment 3).
      (a) the 29 features as submitted (windows bounded by the episode);
      (c) the seven channels and four instantaneous derived features only
          (11 inputs), which need no window and therefore no boundary.
      Both fold designs (submitted folds and two-class folds). The test with
      windows computed on the unlabeled stream is in review_r1_stream.py.
  C2  Metrics re-weighted to field prevalence (Reviewer 1, comment 4), from
      the pooled confusion matrices.
  C3  Episode-level uncertainty (Reviewer 1, comment 5): cluster bootstrap
      over episodes (stratified by class) of pooled accuracy and MCC and of
      pairwise differences; episodes detected per classifier with exact
      binomial intervals.
  C4  One table of which pairwise differences are significant, by test and
      by configuration (Reviewer 1, comment 2).

Outputs: results/review_r1/checks/
"""
import ast, itertools, json, os, sys, time, warnings
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
import config, features, target as tm, pipeline as pl, evaluate as ev
from review_r1_nested import BalancedEpisodeSplit, pairwise_tests
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import matthews_corrcoef, confusion_matrix
from scipy import stats
from joblib import Parallel, delayed

SEED, FOLDS, REPEATS = config.RANDOM_SEED, config.N_OUTER_FOLDS, 3
MODELS = list(config.MODEL_NAMES)
N_JOBS = int(os.environ.get("REVISION_JOBS", "2"))
R1 = os.path.join(config.RESULTS_DIR, os.environ.get("REVIEW_R1_DIR", "review_r1"))
OUT = os.path.join(R1, "checks"); os.makedirs(OUT, exist_ok=True)
FIELD_PREVALENCE = 84514 / 2988798      # Table 2: fault-labeled rows / all rows
S = []


def dump(name, obj):
    json.dump(obj, open(os.path.join(OUT, name), "w"), indent=1, default=float)


def cast(v):
    if not isinstance(v, str): return v
    if v == "None": return None
    try: return ast.literal_eval(v)
    except (ValueError, SyntaxError): return v


mc = json.load(open(os.path.join(config.RESULTS_DIR, "most_common_hyperparameters.json")))["binary"]["smote"]
PARAMS = {m: {k: cast(v) for k, v in mc[m].items()} for m in MODELS}

df = pd.read_csv(config.SUBSAMPLE_CSV)
Xa_df, COLS = features.build_features(df)
assert (Xa_df.index.values == np.arange(len(df))).all()
y = np.asarray(tm.get_target(df, "binary")); g = df["episode_id"].values; code = df["Fault"].values
INST = list(config.RAW_FEATURES) + ["ratio_Ig_Ia", "ratio_Pg_VaIa", "freq_dev", "volt_dev"]
VARIANTS = {"a_all_29_features": Xa_df.values, "c_instantaneous_11": Xa_df[INST].values}


def splits(design):
    out = []
    for r in range(REPEATS):
        cv = (StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + r)
              if design == "main" else BalancedEpisodeSplit(FOLDS, SEED + r))
        out += [(r, f, tr, te) for f, (tr, te) in enumerate(cv.split(Xa_df.values, y, g))]
    return out


def fit_predict(m, X, tr, te):
    p = pl.build_pipeline(m, True, SEED); p.set_params(**PARAMS[m])
    if m == "SVM": p.set_params(clf__probability=False)      # labels do not depend on Platt scaling
    pred = p.fit(X[tr], y[tr]).predict(X[te])
    met = ev.fold_metrics(y[te], pred, None, n_classes=2)
    return {"accuracy": float(met["accuracy"]), "mcc": float(met["mcc"]), "n_train": len(tr), "n_test": len(te)}, pred


def pooled(P):
    yt = np.tile(y, P.shape[0]); yp = P.ravel()
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {"accuracy": float((tp + tn) / len(yt)), "recall": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)), "mcc": float(matthews_corrcoef(yt, yp))}


# ==================================================================== C1
t0 = time.time()
c1, c1_pred = {}, {}
for design in ("main", "balanced"):
    sp = splits(design)
    for v, X in VARIANTS.items():
        jobs = [(m, r, f, tr, te) for m in MODELS for (r, f, tr, te) in sp]
        outs = Parallel(n_jobs=N_JOBS)(delayed(fit_predict)(m, X, tr, te) for (m, r, f, tr, te) in jobs)
        P = {m: np.full((REPEATS, len(y)), -1, dtype=np.int8) for m in MODELS}; pf = {m: [] for m in MODELS}
        for (m, r, f, tr, te), (met, pred) in zip(jobs, outs):
            P[m][r, te] = pred; pf[m].append(met)
        c1[f"{design}/{v}"] = {m: {"accuracy_mean": float(np.mean([x["accuracy"] for x in pf[m]])),
                                   "mcc_fold_mean": float(np.mean([x["mcc"] for x in pf[m]])),
                                   "pooled": pooled(P[m])} for m in MODELS}
        c1_pred[f"{design}/{v}"] = P
        print(f"C1 {design}/{v} done (+{(time.time()-t0)/60:.1f} min)", flush=True)
dump("C1_instantaneous_features.json", c1)
np.savez_compressed(os.path.join(OUT, "C1_oof_predictions.npz"), y=y, episode_id=g,
                    **{k.replace("/", "__") + "__" + m: P[m] for k, P in c1_pred.items() for m in MODELS})
S += ["C1 CLASSIFIERS WITHOUT WINDOWED FEATURES (modal settings, SMOTE, 15 folds)"]
for design in ("main", "balanced"):
    S.append(f"  Fold design: {design}. Mean accuracy / pooled MCC")
    S.append(f"  {'Model':18s} {'(a) all 29 features':>22s} {'(c) 11 instantaneous':>22s}")
    for m in MODELS:
        S.append(f"  {m:18s} " + " ".join(
            f"{c1[f'{design}/{v}'][m]['accuracy_mean']:10.3f} / {c1[f'{design}/{v}'][m]['pooled']['mcc']:.3f}   " for v in VARIANTS))
S.append("")

# ==================================================================== C2
cm = json.load(open(os.path.join(config.RESULTS_DIR, "confusion_matrices_binary_smote.json")))
rows = {m: tuple(np.array(cm[m]).ravel()) for m in MODELS}          # tn, fp, fn, tp (nested, Table 9)
try:
    old = np.load(os.path.join(config.RESULTS_DIR, "revision", "oof_predictions.npz"))
    P = old["R4__VaStump"]; yt = np.tile(old["y"], P.shape[0])
    rows["VaThreshold"] = tuple(confusion_matrix(yt, P.ravel(), labels=[0, 1]).ravel())
except Exception as e:
    print("Va threshold predictions not found:", e)


def at_prevalence(tn, fp, fn, tp, pi):
    tpr, tnr = tp / (tp + fn), tn / (tn + fp)
    TP, FN, FP, TN = pi * tpr, pi * (1 - tpr), (1 - pi) * (1 - tnr), (1 - pi) * tnr
    prec = TP / (TP + FP)
    return {"recall": tpr, "specificity": tnr, "balanced_accuracy": (tpr + tnr) / 2, "accuracy": TP + TN,
            "precision": prec, "f1": 2 * prec * tpr / (prec + tpr),
            "mcc": (TP * TN - FP * FN) / np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)),
            "false_alarms_per_1000_readings": 1000 * FP, "missed_fault_readings_per_1000": 1000 * FN}


c2 = {m: {"benchmark_32.7pct": at_prevalence(*v, 20400 / 62400), "field_2.83pct": at_prevalence(*v, FIELD_PREVALENCE)}
      for m, v in rows.items()}
dump("C2_field_prevalence.json", {"field_prevalence": FIELD_PREVALENCE, "metrics": c2})
S += [f"C2 METRICS RE-WEIGHTED TO FIELD PREVALENCE ({100*FIELD_PREVALENCE:.2f}%), pooled out-of-fold counts",
      f"  {'Model':18s} {'Recall':>7s} {'Spec':>7s} {'BalAcc':>7s} | {'Prec32.7':>8s} {'MCC32.7':>8s} | {'Prec2.83':>8s} {'MCC2.83':>8s} {'Acc2.83':>8s} {'FA/1000':>8s}"]
for m, v in c2.items():
    b, f = v["benchmark_32.7pct"], v["field_2.83pct"]
    S.append(f"  {m:18s} {b['recall']:7.3f} {b['specificity']:7.3f} {b['balanced_accuracy']:7.3f} | {b['precision']:8.3f} {b['mcc']:8.3f} | "
             f"{f['precision']:8.3f} {f['mcc']:8.3f} {f['accuracy']:8.3f} {f['false_alarms_per_1000_readings']:8.1f}")
S.append("  Always predicting no fault at field prevalence: accuracy %.3f, MCC 0." % (1 - FIELD_PREVALENCE))
S.append("")

# ==================================================================== C3
B = 10000
ep_ids = np.unique(g); ep_lab = np.array([y[g == e][0] for e in ep_ids])


def ep_counts(P):
    """Per-episode TP, FN, TN, FP summed over repeats."""
    out = np.zeros((len(ep_ids), 4))
    for i, e in enumerate(ep_ids):
        p = P[:, g == e].ravel()
        out[i] = ((p == 1).sum(), (p == 0).sum(), 0, 0) if ep_lab[i] == 1 else (0, 0, (p == 0).sum(), (p == 1).sum())
    return out


def acc_mcc(c):
    tp, fn, tn, fp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp + tn) / (tp + fn + tn + fp), np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)


rng = np.random.default_rng(SEED)
fi, ni = np.where(ep_lab == 1)[0], np.where(ep_lab == 0)[0]
draw = np.concatenate([rng.choice(fi, (B, len(fi))), rng.choice(ni, (B, len(ni)))], axis=1)   # same resamples for all
sources = {}
for tag, path, prefix in (("nested_main_draw15", os.path.join(R1, "nested_main_draw15", "oof_predictions.npz"), "selected__"),
                          ("nested_balanced_exhaustive", os.path.join(R1, "nested_balanced_exhaustive", "oof_predictions.npz"), "selected__"),
                          ("modal_main", os.path.join(config.RESULTS_DIR, "revision", "oof_predictions.npz"), "R4__"),
                          ("modal_balanced", os.path.join(config.RESULTS_DIR, "revision", "oof_predictions.npz"), "R7__")):
    if os.path.exists(path):
        z = np.load(path); assert (z["y"] == y).all()
        sources[tag] = {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}
c3 = {}
for tag, preds in sources.items():
    names = [m for m in MODELS + ["VaStump"] if m in preds]
    boot = {m: acc_mcc(ep_counts(preds[m])[draw].sum(axis=1)) for m in names}
    point = {m: acc_mcc(ep_counts(preds[m]).sum(axis=0)) for m in names}
    res = {"per_model": {}, "pairwise": [], "episodes_detected": {}}
    for m in names:
        res["per_model"][m] = {"accuracy": float(point[m][0]), "accuracy_ci95": [float(x) for x in np.percentile(boot[m][0], [2.5, 97.5])],
                               "mcc": float(point[m][1]), "mcc_ci95": [float(x) for x in np.percentile(boot[m][1], [2.5, 97.5])]}
        ec = ep_counts(preds[m]); rec = ec[fi, 0] / (ec[fi, 0] + ec[fi, 1]); k = int((rec >= 0.5).sum())
        lo, hi = stats.beta.ppf(.025, k, 17 - k + 1) if k > 0 else 0.0, stats.beta.ppf(.975, k + 1, 17 - k) if k < 17 else 1.0
        res["episodes_detected"][m] = {"detected_of_17": k, "exact_ci95": [float(lo), float(hi)]}
    for a, b in itertools.combinations(names, 2):
        for j, met in enumerate(("accuracy", "mcc")):
            dlt = boot[a][j] - boot[b][j]
            res["pairwise"].append({"a": a, "b": b, "metric": met, "diff": float(point[a][j] - point[b][j]),
                                    "ci95": [float(x) for x in np.percentile(dlt, [2.5, 97.5])],
                                    "excludes_zero": bool(np.percentile(dlt, 2.5) > 0 or np.percentile(dlt, 97.5) < 0)})
    c3[tag] = res
    S.append(f"C3 EPISODE-LEVEL CLUSTER BOOTSTRAP ({B} resamples of the 17 fault and 7 no-fault episodes), source: {tag}")
    S.append(f"  {'Model':18s} {'pooled acc [95% CI]':>26s} {'pooled MCC [95% CI]':>26s}  episodes detected (recall >= 0.5) [exact 95% CI]")
    for m in names:
        p = res["per_model"][m]; e = res["episodes_detected"][m]
        S.append(f"  {m:18s} {p['accuracy']:.3f} [{p['accuracy_ci95'][0]:.3f}, {p['accuracy_ci95'][1]:.3f}]      "
                 f"{p['mcc']:.3f} [{p['mcc_ci95'][0]:.3f}, {p['mcc_ci95'][1]:.3f}]      {e['detected_of_17']}/17 "
                 f"[{e['exact_ci95'][0]:.2f}, {e['exact_ci95'][1]:.2f}]")
    ex = [f"{r['a']} vs {r['b']} ({r['metric']}, {r['diff']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}])" for r in res["pairwise"] if r["excludes_zero"]]
    S.append("  Pairwise differences whose 95% interval excludes zero: " + ("; ".join(ex) if ex else "none"))
    S.append("")
dump("C3_episode_bootstrap.json", c3)

# ==================================================================== C4
c4 = {}
cfgs = {}
p_ = os.path.join(R1, "nested_main_draw15", "pairwise_tests.json")
if os.path.exists(p_): cfgs["submitted folds, nested 15-draw search"] = json.load(open(p_))["selected"]
p_ = os.path.join(config.RESULTS_DIR, "revision", "R4_pairwise_tests.json")
if os.path.exists(p_):
    t = json.load(open(p_)); cfgs["submitted folds, fixed settings (Table 5)"] = {k: [r for r in v if "VaStump" not in (r["a"], r["b"])] for k, v in t.items()}
p_ = os.path.join(R1, "nested_balanced_exhaustive", "pairwise_tests.json")
if os.path.exists(p_):
    t = json.load(open(p_)); cfgs["two-class folds, nested exhaustive search"] = t["selected"]; cfgs["two-class folds, nested 15-draw search"] = t["draw15"]
p_ = os.path.join(config.RESULTS_DIR, "revision", "R7_pairwise_tests.json")
if os.path.exists(p_):
    t = json.load(open(p_)); cfgs["two-class folds, fixed settings (Table 5)"] = {k: [r for r in v if "VaStump" not in (r["a"], r["b"])] for k, v in t.items()}
S.append("C4 PAIRWISE TESTS BY CONFIGURATION (21 pairs among the seven classifiers; Holm within metric)")
for name, t in cfgs.items():
    c4[name] = {}
    for metric in ("accuracy", "mcc"):
        rows_ = t[metric]
        # Holm over the 21 classifier pairs only (the saved fixed-setting files adjusted over 28 pairs with the threshold)
        from review_r1_nested import holm
        w = holm([r["p_wilcoxon"] for r in rows_]); c = holm([r["p_corrected_t"] for r in rows_])
        sig_w = [(r["a"], r["b"], w[i]) for i, r in enumerate(rows_) if w[i] < .05]
        sig_c = [(r["a"], r["b"], c[i]) for i, r in enumerate(rows_) if c[i] < .05]
        c4[name][metric] = {"wilcoxon_holm_significant": sig_w, "corrected_t_holm_significant": sig_c,
                            "min_wilcoxon_holm": float(min(w)), "min_corrected_t_holm": float(min(c)),
                            "min_corrected_t_unadjusted": float(min(r["p_corrected_t"] for r in rows_)),
                            "n_wilcoxon_unadjusted_lt_05": int(sum(r["p_wilcoxon"] < .05 for r in rows_)),
                            "n_corrected_t_unadjusted_lt_05": int(sum(r["p_corrected_t"] < .05 for r in rows_))}
        S.append(f"  {name} | {metric}: Wilcoxon+Holm: " + ("; ".join(f"{a} vs {b} ({p:.3f})" for a, b, p in sig_w) or "none") +
                 f" | corrected t+Holm: " + ("; ".join(f"{a} vs {b} ({p:.3f})" for a, b, p in sig_c) or "none") +
                 f" | smallest corrected-t p: {c4[name][metric]['min_corrected_t_unadjusted']:.3f} unadjusted, {min(c):.3f} adjusted")
dump("C4_tests_by_configuration.json", c4)
S.append("")
open(os.path.join(OUT, "SUMMARY.txt"), "w").write("\n".join(S) + "\n")
print("\n".join(S))
