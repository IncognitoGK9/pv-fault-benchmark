"""
review_r1_stream.py

Evaluation on the full, continuous record (IEEE Access revision R1,
Reviewer 1, comments 3 and 4). Needs the raw file
dt2_electrical_production_inverter_1_with_faults.csv (2,988,798 rows).

What it does
  * Computes the 29 features on the raw stream in time order with no use of
    the fault label: rolling windows and first differences run across every
    fault onset and end, as they would in a deployed detector.
  * Trains each classifier (modal settings of Table 5, SMOTE in the training
    fold) on the benchmark rows of the training episodes only, exactly as in
    the paper (StratifiedGroupKFold on the episode identifier, seeds 42 to
    44), but with the stream features.
  * Tests it on rows it has never seen from episodes it has never seen: every
    raw row of the held-out fault episodes (84,514 fault rows in total, not
    only the 400-row slices), and the raw rows of the held-out no-fault
    episodes, including the 11 no-fault episodes that the benchmark does not
    use at all (these are dealt to the five folds in turn). No-fault rows are
    thinned to every 20th reading to bound the runtime.
  Each raw row therefore receives one out-of-fold prediction per repeat, at
  the true class balance of the record once the thinning is weighted back.

Outputs (results/review_r1/stream/): SUMMARY.txt, stream_summary.json,
per_episode_full_recall.csv

Usage:  python review_r1_stream.py [/path/to/dt2_..._with_faults.csv]
        (default: the locations listed in config.py, e.g. data/)
"""
import ast, json, os, sys, time, warnings
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
import config
if len(sys.argv) > 1: config.RAW_CSV = sys.argv[1]
import features, pipeline as pl, prepare_dataset as prep
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from joblib import Parallel, delayed

SEED, FOLDS, REPEATS, THIN = config.RANDOM_SEED, config.N_OUTER_FOLDS, 3, 20
MODELS = list(config.MODEL_NAMES); ALL = MODELS + ["VaStump"]
N_JOBS = int(os.environ.get("REVISION_JOBS", "2"))
OUT = os.path.join(config.RESULTS_DIR, os.environ.get("REVIEW_R1_DIR", "review_r1"), "stream"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(m): print(f"[+{(time.time()-T0)/60:5.1f} min] {m}", flush=True)


def cast(v):
    if not isinstance(v, str): return v
    if v == "None": return None
    try: return ast.literal_eval(v)
    except (ValueError, SyntaxError): return v


mc = json.load(open(os.path.join(config.RESULTS_DIR, "most_common_hyperparameters.json")))["binary"]["smote"]
PARAMS = {m: {k: cast(v) for k, v in mc[m].items()} for m in MODELS}

# ------------------------------------------------------------------ data
raw = prep.segment(prep.load_raw())
log(f"raw record: {len(raw):,} rows, {raw.episode_id.nunique()} episodes, fault share {raw.fault_bin.mean():.4f}")
Xs_df, COLS = features.build_features(raw.assign(episode_id=0))        # one group: label-free stream features
assert (Xs_df.index.values == np.arange(len(raw))).all()
XS = Xs_df.values.astype(np.float32); del Xs_df
y_raw = raw.fault_bin.values; g_raw = raw.episode_id.values; code_raw = raw.Fault.values
VA = COLS.index("Va")

bench = pd.read_csv(config.SUBSAMPLE_CSV)
key_raw = pd.to_datetime(raw.time, utc=True).astype("int64").values
key_b = pd.to_datetime(bench.time, utc=True).astype("int64").values
assert len(np.unique(key_raw)) == len(key_raw), "raw timestamps must be unique"
pos = pd.Series(np.arange(len(raw)), index=key_raw).reindex(key_b).values
assert not np.isnan(pos).any(); pos = pos.astype(int)
assert (g_raw[pos] == bench.episode_id.values).all() and (y_raw[pos] == (bench.Fault != 0).astype(int).values).all()
Xb_df, COLS_B = features.build_features(bench)                           # episode-bounded, as submitted
assert COLS_B == COLS
diff_rows = (np.abs(Xb_df.values - XS[pos]) > 1e-4).any(axis=1)
yb = y_raw[pos]; gb = bench.episode_id.values
log(f"benchmark rows located in the stream; {diff_rows.sum()} of {len(pos)} rows have different features "
    f"under stream windows ({(diff_rows & (yb == 1)).sum()} fault, {(diff_rows & (yb == 0)).sum()} no fault)")

ep_all = np.unique(g_raw); ep_lab = {e: int(y_raw[g_raw == e][0]) for e in ep_all}
unused = [e for e in ep_all if e not in set(gb)]
assert all(ep_lab[e] == 0 for e in unused)
# onset position of every row inside its episode (0 = first reading after the state change)
since = raw.groupby("episode_id").cumcount().values
keep = (y_raw == 1) | (np.arange(len(raw)) % THIN == 0)                  # all fault rows, every 20th no-fault row
in_bench_ep = np.isin(g_raw, np.unique(gb))


def fit_predict(m, tr_pos, te_idx):
    if m == "VaStump":
        clf = DecisionTreeClassifier(max_depth=1, random_state=SEED).fit(XS[tr_pos][:, [VA]], y_raw[tr_pos])
        return clf.predict(XS[te_idx][:, [VA]]).astype(np.int8)
    p = pl.build_pipeline(m, True, SEED); p.set_params(**PARAMS[m])
    if m == "SVM": p.set_params(clf__probability=False)
    p.fit(XS[tr_pos].astype(np.float64), y_raw[tr_pos])
    out = np.empty(len(te_idx), dtype=np.int8)
    for a in range(0, len(te_idx), 50000):
        out[a:a + 50000] = p.predict(XS[te_idx[a:a + 50000]].astype(np.float64))
    return out


jobs = []
for r in range(REPEATS):
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + r)
    for f, (tr, te) in enumerate(cv.split(np.zeros(len(yb)), yb, gb)):
        test_eps = set(np.unique(gb[te])) | {e for i, e in enumerate(unused) if (i + r) % FOLDS == f}
        te_idx = np.where(np.isin(g_raw, list(test_eps)) & keep)[0]
        for m in ALL: jobs.append((m, r, f, pos[tr], te_idx))
log(f"{len(jobs)} fits")
outs = Parallel(n_jobs=N_JOBS)(delayed(fit_predict)(m, trp, tei) for (m, r, f, trp, tei) in jobs)
pred = {m: np.full((REPEATS, len(raw)), -1, dtype=np.int8) for m in ALL}
for (m, r, f, trp, tei), o in zip(jobs, outs): pred[m][r, tei] = o
log("fits done")

# --------------------------------------------------------------- summary
PI = float(y_raw.mean())
day = raw.Pg.values > 5
res, ep_rows = {}, []
for m in ALL:
    P = pred[m]; ok = P >= 0
    assert (ok.sum(axis=0)[keep] == REPEATS).all()
    f_ = (y_raw == 1) & keep; n_ = (y_raw == 0) & keep
    rec = float((P[:, f_] == 1).mean()); spec = float((P[:, n_] == 0).mean())
    prec = PI * rec / (PI * rec + (1 - PI) * (1 - spec))
    TP, FN, FP, TN = PI * rec, PI * (1 - rec), (1 - PI) * (1 - spec), (1 - PI) * spec
    r_ = {"recall_all_fault_rows": rec, "specificity_all_no_fault_rows": spec,
          "specificity_daytime": float((P[:, n_ & day] == 0).mean()),
          "specificity_zero_output": float((P[:, n_ & ~day] == 0).mean()),
          "specificity_unused_no_fault_episodes": float((P[:, n_ & ~in_bench_ep] == 0).mean()),
          "specificity_benchmark_no_fault_episodes_full": float((P[:, n_ & in_bench_ep] == 0).mean()),
          "precision_at_record_prevalence": float(prec), "accuracy_at_record_prevalence": float(TP + TN),
          "mcc_at_record_prevalence": float((TP * TN - FP * FN) / np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))),
          "false_alarms_per_1000_readings": float(1000 * FP),
          "recall_benchmark_slices": float((P[:, pos[yb == 1]] == 1).mean()),
          "recall_first_60s_after_onset": float((P[:, f_ & (since < 10)] == 1).mean()),
          "recall_after_first_60s": float((P[:, f_ & (since >= 10)] == 1).mean()),
          "per_code_recall": {str(c): float((P[:, f_ & (code_raw == c)] == 1).mean()) for c in sorted(set(code_raw[y_raw == 1]))}}
    delays, det = [], 0
    for e in [e for e in ep_all if ep_lab[e] == 1]:
        idx = np.where(g_raw == e)[0]; full = float((P[:, idx] == 1).mean())
        sl = pos[gb == e]; d_ = []
        for r in range(REPEATS):
            run = np.convolve((P[r, idx] == 1).astype(int), np.ones(5, int), "valid")
            hit = np.where(run == 5)[0]
            d_.append(float(hit[0] * 6) if len(hit) else np.nan)
        ep_rows.append({"model": m, "episode_id": int(e), "code": float(code_raw[idx[0]]), "n_rows_full": int(len(idx)),
                        "recall_full_episode": full, "recall_benchmark_slice": float((P[:, sl] == 1).mean()),
                        "delay_to_5_consecutive_alarms_s_median": float(np.nanmedian(d_)) if not np.all(np.isnan(d_)) else None})
        if full >= 0.5:
            det += 1; delays.append(np.nanmedian(d_))
    mine = [x for x in ep_rows if x["model"] == m]
    r_["episode_mean_recall_full_episodes"] = float(np.mean([x["recall_full_episode"] for x in mine]))
    r_["episode_mean_recall_benchmark_slices"] = float(np.mean([x["recall_benchmark_slice"] for x in mine]))
    r_["fault_episodes_with_full_recall_ge_0.5"] = det
    r_["median_delay_s_detected_episodes"] = float(np.nanmedian(delays)) if delays else None
    r_["max_delay_s_detected_episodes"] = float(np.nanmax(delays)) if delays else None
    res[m] = r_
pd.DataFrame(ep_rows).to_csv(os.path.join(OUT, "per_episode_full_recall.csv"), index=False)
meta = {"raw_rows": int(len(raw)), "record_prevalence": PI, "fault_rows_tested": int(((y_raw == 1) & keep).sum()),
        "no_fault_rows_tested": int(((y_raw == 0) & keep).sum()), "no_fault_thinning": THIN,
        "unused_no_fault_episodes": len(unused), "benchmark_rows_with_changed_features": int(diff_rows.sum()),
        "benchmark_fault_rows_with_changed_features": int((diff_rows & (yb == 1)).sum())}
json.dump({"meta": meta, "models": res}, open(os.path.join(OUT, "stream_summary.json"), "w"), indent=1)
L = ["FULL-RECORD EVALUATION WITH LABEL-FREE STREAM FEATURES (modal settings, SMOTE, 3 repeats x 5 episode-grouped folds)",
     f"  Record: {len(raw):,} rows, fault share {100*PI:.2f}%. Tested: {meta['fault_rows_tested']:,} fault rows (all) and "
     f"{meta['no_fault_rows_tested']:,} no-fault rows (every {THIN}th), each predicted by a model that saw no row of its episode.",
     f"  {len(unused)} no-fault episodes are outside the benchmark. Stream windows change the features of "
     f"{meta['benchmark_rows_with_changed_features']} of {len(pos)} benchmark rows.", "",
     f"  {'Model':18s} {'Recall':>7s} {'Spec':>7s} {'SpecDay':>8s} {'SpecZero':>8s} {'SpecNew':>8s} | {'Prec':>6s} {'MCC':>6s} {'Acc':>6s} {'FA/1000':>8s} | {'RecSlice':>8s} {'Rec<60s':>8s} {'Rec>60s':>8s} | {'Det/17':>6s} {'DelayMed':>8s} {'DelayMax':>8s} | {'EpRecFull':>9s} {'EpRecSlice':>10s}"]
for m in ALL:
    v = res[m]
    L.append(f"  {m:18s} {v['recall_all_fault_rows']:7.3f} {v['specificity_all_no_fault_rows']:7.3f} {v['specificity_daytime']:8.3f} "
             f"{v['specificity_zero_output']:8.3f} {v['specificity_unused_no_fault_episodes']:8.3f} | {v['precision_at_record_prevalence']:6.3f} "
             f"{v['mcc_at_record_prevalence']:6.3f} {v['accuracy_at_record_prevalence']:6.3f} {v['false_alarms_per_1000_readings']:8.1f} | "
             f"{v['recall_benchmark_slices']:8.3f} {v['recall_first_60s_after_onset']:8.3f} {v['recall_after_first_60s']:8.3f} | "
             f"{v['fault_episodes_with_full_recall_ge_0.5']:6d} {str(v['median_delay_s_detected_episodes']):>8s} {str(v['max_delay_s_detected_episodes']):>8s} | "
             f"{v['episode_mean_recall_full_episodes']:9.3f} {v['episode_mean_recall_benchmark_slices']:10.3f}")
L += ["  Spec: all no-fault rows; SpecDay: grid power above 5 W; SpecZero: zero output (night, dawn, dusk); SpecNew: the no-fault",
      "  episodes outside the benchmark. Prec, MCC, Acc, FA/1000 at the prevalence of the record. RecSlice: the benchmark slices only.",
      "  Rec<60s: first ten readings after each fault onset. Delay: seconds from onset to five consecutive alarms.",
      "  EpRecFull, EpRecSlice: recall averaged over the 17 fault episodes (each episode weighted equally), full episodes and benchmark slices.", "",
      "  Per-fault-code recall on all rows of each code:"]
codes = sorted(res[ALL[0]]["per_code_recall"])
L.append("  " + f"{'Model':18s} " + " ".join(f"{c:>7s}" for c in codes))
for m in ALL: L.append("  " + f"{m:18s} " + " ".join(f"{res[m]['per_code_recall'][c]:7.3f}" for c in codes))
L.append(f"\nTotal time: {(time.time()-T0)/60:.1f} min")
open(os.path.join(OUT, "SUMMARY.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
