# AG-LNS experiment data

Use [paper_final/paper_tables.md](paper_final/paper_tables.md) for the 12-suite comparison. Keep new measurements in a separate output directory so the recorded results remain reproducible.

| Directory or file | Purpose |
| --- | --- |
| [paper_final/stage1_2](paper_final/stage1_2) | Selector experiments, component ablations and timing measurements |
| [paper_final/stage3](paper_final/stage3) | Per-method runs, verified MILP bounds, terrain comparisons and trajectories |
| [paper_final](paper_final) | Combined statistics, per-instance CSV, paired contrasts and figures |
| [final_journal/journal_summary.json](final_journal/journal_summary.json) | Historical MILP comparison input required by the paper aggregation script |
| [final_journal](final_journal) and [p1_journal/seeds](p1_journal/seeds) | Legacy checkpoints and logs used by different runners, including the four-seed baselines |
| [lns_branch/checkpoints](lns_branch/checkpoints) and [lns_branch/hybrid_specialist/checkpoints](lns_branch/hybrid_specialist/checkpoints) | Original and hybrid controller weights and training logs |
| [lns_branch/diagnostics](lns_branch/diagnostics) and [lns_branch/priority3](lns_branch/priority3) | Historical timing and operator diagnostics for solver development |

The [terrain patches and source manifest](../ag_lns/data) are separate from the simulation outputs.

Rebuild the paper statistics from the repository root with `python -m scripts.build_journal_paper_assets --out_dir runs/reproduced`. The historical worker outputs, preliminary evaluations and old trajectory previews are available in commit `39d694680ff4900a15dc4938561b78a30c4f75d6`. To inspect them without overwriting a new experiment, export that snapshot with `git archive -o ../ag-lns-runs-39d6946.zip 39d6946 runs`.
