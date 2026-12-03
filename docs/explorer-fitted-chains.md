# Explore changes while keeping the fitted model

Choose a fitted-tree or XGBoost preset in the main generator picker and generate
a dataset. Common settings remain in the main form; the following controls are
optional.

1. Open **Edit & compare → Optional: build a nested policy chain**.
2. Select **Prepare nested policy settings**. The default hard policy samples
   from the displayed episode, keeping historical fitting identities separate.
3. Choose **Original graph** or **Current parent** as the sampling basis. Current
   includes earlier changes when computing parameter values and bounds.
4. Append a step. Each step is saved with the original source and immediate
   parent. Later writes to the same location win; a soft parameter edit keeps
   earlier clamps.
5. In **How it works**, select original rows for the generation graph. It shows
   original, parent and current values. Population-XGBoost fit rows have their
   own separate scope.
6. Download the exact chain record, replay, or reopen its saved archive. Reset
   opens the original source; the saved chain remains available.

The retained fit is frozen. Changing exported parameters does not train a new
model, redraw fitted parameter priors or replace historical fitting data. To fit
a changed mechanism, select its source constructor and generate explicitly.

Frozen support-fitted graphs can retain historical fitting identities while
sampling another query episode. Actual-parent population-XGBoost support and
batch-reference sources instead keep their fixed query identity; independent
ancestor sources allow distinct query identities. The picker supplies compatible
defaults and preserves user identities that already satisfy this boundary.

Observed or otherwise receipt-wrapped tasks cannot be used as chain parents.
Open the clean source first; missingness and transformations are never silently
removed. Nested chains over coupled actual batch passes remain unsupported;
this differs from the supported frozen batch-reference fitted graphs.

The local checks qualify generation, custody and replay. They do not establish
hosted Colab behavior or downstream training usefulness.
