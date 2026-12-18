# Archived TorchData-Manual results

These tables preserve existing measurements. They cover the available runs
for the three study models. They are independent of the single-query program.
No runs were launched to fill gaps. Model labels normalize DeepSeek to
`deepseek-v3.2`. A source identifier identifies the evaluation directory or
retrieval report where available.

**Comparison limits.** The original workspace graph matched the transition
counts of the merged corpus, including sequences from all 100 benchmark
solutions. No graph hash establishes the exact graph used for every historical
run. The [public graph](../data/README.md) was rebuilt separately. The full
GRASP generation snapshots enable executability feedback, while the ablation
runner disables feedback. The sample-level repair history of the archived
evaluations is unverified. Do not interpret differences between these files as
controlled component effects or as performance of the public graph.

## RQ1 · Code generation and cost

- [Pass@k](RQ1/pass_at_k.csv) covers 14 method/model pairs with 100 tasks and
  10 samples each. Values are percentages. Pass@1, Pass@3 and Pass@5 were
  checked against the [execution outcomes](RQ1/execution_outcomes.csv) by
  grouping on source and task ID and checking unique sample indices 1–10.
  Error messages, standard streams, local paths and generated code are omitted.
- [CAPIR with DeepSeek](RQ1/capir_single_sample.json) contains only one
  sample per task. It preserves the source JSON convention of a fraction
  for Pass@1. No Pass@3 or Pass@5 was available for this run.
- [Cost](RQ1/llm_cost.csv) reports the available DeepSeek measurements for
  five methods. These runs measured one sample per task. Token and call
  columns are averages per task. Cache hit rates are fractions.

## RQ2 · Plan quality

[Automatic scores](RQ2/automatic_evaluation.csv) come from the plan metrics
ledger for the initial, refined and baseline plans. The [human summary](RQ2/human_summary.csv)
and [task averages](RQ2/human_task_averages.csv) cover DeepSeek plans and
three dimensions of plan quality. The summary uses rating-level statistics.
The task file contains averages, without rater or assignment group identifiers.

## RQ3 · API retrieval

[Macro averages](RQ3/api_retrieval.csv) and [task scores](RQ3/per_task.csv)
come from 35 individual retrieval JSON reports. Precision, recall and F1 are
fractions. Each report contains 100 distinct task IDs. The available depths
vary by model. A dash denotes an unspecified model in the report. Oracle-plan
variants remain separate and appear only here. The source column distinguishes
reports with different settings.

The older consolidated retrieval CSV disagreed with the individual JSON
reports in 23 of 28 rows at matching method, model and depth. This archive
uses the JSON reports because their macro values agree with the corresponding
per-task averages to within 0.00011, allowing for stored rounding. These
records have not been reconciled with a final manuscript table.

## RQ4 · Component ablations

[Pass@k](RQ4/pass_at_k.csv) and [execution outcomes](RQ4/execution_outcomes.csv)
use the same units and sample checks as RQ1 for 12 ablation runs. The source
slug `no_semantic_recall` corresponds to **w/o Similarity Recall**. The RQ1
full-model scores are kept separate because of the repair caveat above.
