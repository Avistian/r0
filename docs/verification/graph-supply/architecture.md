# Which weights does the throughput estimate include?

Every classification table trains one 27,552,250-parameter specialist.
Every regression table trains one 28,544,983-parameter specialist.
Together they occupy 56,097,233 parameters. A batch uses only its own
network. To price 50M tables, count each table once, and sum the two
specialists' times. The schedule contains 33,342,828 classification and
16,657,172 regression tables. The [live qualification](qualification.md)
kept both states on the same device.

The paper-size [local control](shared-check.jsonl) counted 29,102,817
parameters in a shared model. On two CPU updates of two 64 × 12 tables
each, the trunk changed on both steps. The inactive head received no
gradient and its weights stayed exactly fixed. Classification produced
ten scores per query row, regression 999 quantiles. The control used
FP32 and the prior FullMuon test driver. It checks wiring only. It
provides no throughput, generalization or convergence estimate. The
Step 0f speed trials use fused AdamW.

The shared model has fewer weights to store. The main transformer
operations still run once per input, and both task types now update the
same representation. Halving the total parameter inventory would not
halve the time for a fixed number of tables. The [operation counter](../../../scripts/graph_supply/demand.py)
uses the actual numbers of rows, features, outputs and attention tokens
for the active head.

## Precedents

- The TabICLv2 project provides separate [classifier](https://github.com/soda-inria/tabicl/blob/main/scripts/train_v2_clf_stage1.sh)
  and [regressor](https://github.com/soda-inria/tabicl/blob/main/scripts/train_v2_reg_stage1.sh)
  training recipes. The regression objective predicts quantiles. Training
  scripts for both heads follow a staged increase in context length.
- Earlier [TabPFN releases](https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/model_loading.py)
  distribute task-specific models. The [TabPFN 3.5 report](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/tabpfn-v3.5-report.pdf#page=9)
  describes joint training of a common backbone with distinct target
  encoders and output heads. [TabDPT](https://arxiv.org/pdf/2410.18164#page=4)
  also describes a shared predictor with two heads.
- [Mitra-v2](https://arxiv.org/pdf/2609.04540#page=5) uses a common
  design and reports separate classification and regression checkpoints.
  A shared architecture alone does not establish that the released
  parameters are tied.
- [NVIDIA Kumo Tabular, Tables 1 and 2](https://arxiv.org/pdf/2611.23001#page=7)
  reports separate small models with about 27.5M and 28.5M parameters.
  Its three stages supply 32M, 5.12M and 1.536M tables per specialist.
  The combined 77.312M across those two runs exceeds the proposed 50M.
  Different shapes, hardware, kernels and workloads prevent translating
  that pretraining result directly into a Modal bill.

## Later comparison

Keep this two-specialist system as the baseline. First verify the new
input law and the performance gates. In a separate experiment, train
the shared and specialist candidates from scratch on matched input
digests with the same task order, counts, validation splits and compute
accounting. Record both task scores at step zero and throughout training.
Compare at equal tables and at equal cost. Only then change the
architecture. These are suggested controls for a future decision.
