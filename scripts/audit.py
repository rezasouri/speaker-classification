import sys
from pathlib import Path

from speaker_classification.dataset import audit

summary = audit(Path(sys.argv[1]), 0.6)
print({key: value for key, value in summary.items() if key != "speakers_detail"}, flush=True)
