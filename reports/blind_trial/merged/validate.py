from pathlib import Path
import json, hashlib
import pandas as pd
from speaker_classification.evaluation import clustering_metrics
out = Path(__file__).parent
path = out/'predictions.csv'
digest = hashlib.sha256(path.read_bytes()).hexdigest()
pred = pd.read_csv(path)
truth = pd.read_parquet('metadata/ground_truth.parquet',columns=['audio_id','speaker'])
df = pred.merge(truth,how='left',validate='one_to_one')
assert df.speaker.notna().all()
accepted = df[df.cluster>=0]
report = {'sha256':digest,'status':df.status.value_counts().to_dict()}
for name,rows in [('all',df),('accepted',accepted)]:
    report[name] = clustering_metrics(rows.speaker.to_numpy(),rows.cluster.to_numpy())
table = pd.crosstab(accepted.speaker,accepted.cluster)
table.to_csv(out/'contingency.csv')
report.update(mixed_clusters=int((table.gt(0).sum(axis=0)>1).sum()),split_speakers=int((table.gt(0).sum(axis=1)>1).sum()),minority_recordings=int((table.sum()-table.max()).sum()))
print(report)
(out/'metrics.json').write_text(json.dumps(report,indent=2))
