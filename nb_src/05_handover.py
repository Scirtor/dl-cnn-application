#%% md
# 05 - Detector handover (Task 5)
Run the same command-line tool on the red-team file and a seeded sample of held-out log blocks. No URLs are opened.
#%%
import json, subprocess, sys
import pandas as pd
sample = pd.read_parquet("data/hdfs_test.parquet").sample(n=20, random_state=42)
sample[["events"]].to_csv("hdfs_sample.csv", index=False)
for inp, out in [("redteam_urls.csv", "redteam_predictions.csv"), ("hdfs_sample.csv", "hdfs_predictions.csv")]:
    subprocess.run([sys.executable, "predict.py", inp, out], check=True)
    print(pd.read_csv(out).head().to_string(index=False))
#%% md
## Forecast
Use held-out alert prevalence as the estimate for 10,000 new inputs. The estimate assumes the same class mix and operating threshold.
#%%
url = json.load(open("outputs/02_results.json"))
hdfs = pd.read_csv("outputs/hdfs_test_table.csv")
r = hdfs[(hdfs["test subset"] == "all blocks") & (hdfs.model == "LSTM")].iloc[0]
urlr = url["test"]["CNN"]
log_alerts = (r["anomalies"] - r["missed"] + r["false alarms"]) / r["blocks"] * 10000
print(f"URL CNN: PR-AUC {urlr['PR-AUC']:.4f}, {urlr['alerts per 10000']:.0f} alerts per 10,000 URLs")
print(f"Log LSTM: PR-AUC {r['PR-AUC']:.4f}, {log_alerts:.0f} alerts per 10,000 blocks")
print(f"Log false alerts per 10,000 blocks: {r['false alarms']/r['blocks']*10000:.1f}")
#%% md
## CISO brief
Deploy the URL CNN and log LSTM in a monitored pilot with analyst review. The held-out results provide an initial operating estimate, but the URL data has a strong formatting shortcut. A phishing address can imitate the HTTPS and www pattern of legitimate examples, while ordinary links with paths may trigger alerts. Expected email false alarms depend on the share of legitimate traffic; use the measured URL false-positive rate and the observed production mix to estimate workload. The LSTM reduces false alerts on the held-out blocks but misses some anomalies. Collect a labelled sample of current traffic, monitor both error types and recalibrate thresholds on a separate validation set before expanding deployment.
#%%
print(f"URL test FPR: {urlr['FPR']:.5f}; at 10,000 legitimate emails: {10000*urlr['FPR']:.1f} false alerts")
