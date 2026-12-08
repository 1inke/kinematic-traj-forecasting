# EXP-SELF-INFO code (T1 history length + T2 information probes)

Requires the repo's Phase 48 and Phase 49 code (imported, not copied):
  <repo>/research_archive/48_demo_fair_v22s/code and <repo>/research_archive/49_exp_where_v22s/code

Full run (Kaggle dual T4, same data root as Phase 48/49):
  python -u selfinfo_batch.py --repo <repo>/research_archive --data-root <ETH/UCY untruncated root> \
      --out /kaggle/working/selfinfo_out --stages A,B --gpus 0,1
Stage A only (main answer, 30 runs):  --stages A
Skip the CPU probe step (run later):  --skip-t2, then
  PYTHONPATH=<code48>:<code49>:<this dir> python -u probe_selfinfo_t2.py --runs <out>/runs \
      --out SELFINFO_T2_SUMMARY.json --t1 <out>/SELFINFO_T1_SUMMARY.json

Send back: SELFINFO_T1_SUMMARY.json, SELFINFO_T2_SUMMARY.json, RUN_MANIFEST.json, runs/*/RESULT.json, runs/*/DUMP.json.

Local checks already run (CPU): test_selfinfo_synth.py 20/20 PASS, test_selfinfo_smoke.py SMOKE_PASS (15/15).
