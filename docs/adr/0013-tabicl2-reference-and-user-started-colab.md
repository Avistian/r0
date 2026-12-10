# A small TabICLv2-derived reference with user-started Colab training

Accepted for issue #31 on 2026-12-10. Preserve the column → row → ICL architecture,
grouped features and four CLS states while reducing capacity. Share the backbone;
use separate task encoders and heads, a 32-class declared vocabulary and 19
regression quantiles at 0.05–0.95 with median point decoding. Typed inputs,
context-only preprocessing and independent queries are r0 contracts. This is a
named r0 adaptation, not the upstream checkpoint or a performance reproduction.
See the [implementation contract](../specs/0031-learner.md) for precise differences.

The user's laptop need only run tiny inspection examples. Add a user-started Colab
notebook path for synthetic training under #32. This supplements ADR 0004's Modal
lane for **human-started** execution; agents still may not launch cloud jobs, read
secrets or consume credits directly. The notebook delivered by #31 inspects fixed
parameters and saves inference bundles. #32 owns optimization, task scheduling,
optimizer/RNG/generator checkpoint recovery and training budgets. No paid run or
budget is authorized by this architecture decision.

The earlier row-only candidate remains a comparison. Many-class hierarchy, full
regression distribution/tail reconstruction, Fourier features, QASSMax and other
encoder alternatives remain explicit options for #35; they are not silently
combined into this reference. Shared weights across tasks and the reduced output
heads must be named when comparing with published TabICLv2.
