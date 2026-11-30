"""
review_r1_irradiance.py

Irradiance during each benchmark episode (IEEE Access revision R1, Reviewer 2,
comment 1). Reads the companion meteorological file of the dataset
(dt1_solar_and_meteorological_measurement.csv: DTI diffuse and GTI global
irradiance on the tilted plane, W/m2, 1 s sampling) and reports, for the
logged window of every benchmark episode, the median global irradiance and
the diffuse fraction. The file is used only to explain which episodes show
no voltage step; no classifier uses it.

Usage:  python review_r1_irradiance.py /path/to/dt1_solar_and_meteorological_measurement.csv
Output: results/review_r1/checks/C5_irradiance_by_episode.csv
"""
import io, os, subprocess, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
met_path = sys.argv[1]
sub = pd.read_csv(os.path.join(HERE, "data", "reunion_subsample.csv"), usecols=["time", "Fault", "Pg", "Va", "episode_id"])
ep = sub.groupby("episode_id").agg(code=("Fault", "first"), start=("time", "first"), end=("time", "last"),
                                    n_rows=("time", "size"), median_Pg_W=("Pg", "median"), median_Va_V=("Va", "median")).reset_index()
dates = sorted(set(ep.start.str[:10]) | set(ep.end.str[:10]))
# keep only the days that contain a benchmark episode (grep is much faster than parsing 2.2 GB in pandas)
proc = subprocess.Popen(["grep", "-F"] + [a for d_ in dates for a in ("-e", d_)] + [met_path], stdout=subprocess.PIPE)
met = pd.read_csv(io.BytesIO(proc.communicate()[0]), names=["time", "DTI", "GTI", "TA", "TPV"])
rows = []
for r in ep.itertuples():
    m = met[(met.time >= r.start) & (met.time <= r.end)]          # same UTC offset throughout, so strings order by time
    day = m[m.GTI > 5]
    rows.append({"episode_id": r.episode_id, "code": r.code, "start": r.start, "end": r.end, "n_met_rows": len(m),
                 "median_GTI_Wm2": m.GTI.median(), "q25_GTI": m.GTI.quantile(.25), "q75_GTI": m.GTI.quantile(.75),
                 "median_DTI_Wm2": m.DTI.median(),
                 "diffuse_fraction": (day.DTI.sum() / day.GTI.sum()) if len(day) else float("nan"),
                 "median_module_temp_C": m.TPV.median(), "median_Pg_W": r.median_Pg_W, "median_Va_V": r.median_Va_V})
out = pd.DataFrame(rows)
os.makedirs(os.path.join(HERE, "results", "review_r1", "checks"), exist_ok=True)
out.to_csv(os.path.join(HERE, "results", "review_r1", "checks", "C5_irradiance_by_episode.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(out.round(2).to_string(index=False))
