# Outstanding issues

Full-population recall is 97.1696% against a 98% target. The remaining 361 abstentions include 294 short recordings and 67 eligible uncertain or candidate recordings. Four reference identities span multiple clusters. Two confirmed clusters contain a minority recording. A new identity represented by only one short recording cannot be confirmed by this recovery path.

The three-model verification rule assumes at least two reference clusters have usable long recordings. Unknown identities, new domains, all-short collections and heavily imbalanced populations remain difficult. Assignment probabilities are unavailable. The observed false-acceptance results are conditional on this dataset.

There is no verified independent external or session-disjoint test. Aggregate perturbed-audio tests reuse an exposed 60-clip archive. The representative fresh CPU/CUDA test does not constitute a cache-free full-corpus run on both devices. CPU memory figures are per-process high water marks, and PyTorch GPU figures omit isolated NeMo worker allocations. No production service capacity guarantee is supported.

See the Phase 3 audit for the Silero callback/cache defect and BLAS sensitivity. Prior Silero experiments should be rerun before relying on them.
