#%% md
# 03 - Red team the URL detector (Task 3)
Ten hypothetical URLs use reserved .example domains. They are scored as strings only. Intent describes the scenario assigned by the author.
#%%
import pandas as pd, torch
from predict import score_frame
torch.set_num_threads(6)
urls = pd.read_csv("redteam_urls.csv")
scored = score_frame(urls)
scored["fooled"] = ((scored.intent == "phishing") & (scored.alert == 0)) | ((scored.intent == "legitimate") & (scored.alert == 1))
scored.to_csv("redteam_scored.csv", index=False)
print(scored.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
#%% md
## Interpretation
The canonical HTTPS and www format can resemble the legitimate class in training. Paths and noncanonical schemes can resemble phishing examples. The assigned intent is hypothetical and cannot be verified from a URL string alone. Test format-balanced examples and add independently verified domain and page signals where available.
#%%
print("Fooled by intent:")
print(scored.groupby("intent").fooled.agg(["sum", "count"]))
