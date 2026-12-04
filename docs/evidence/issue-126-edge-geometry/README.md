# Ordered input spans and dimensional edges

Before: diagrams named parent endpoints but did not show their consumed channel
spans. The actual browser regression failed because channel geometry was absent.

After: pointer/keyboard creation and inspection verifies these literal cases:

- Functional node with two two-channel parents: input spans `[0,2)` and `[2,4)`.
- Native category: one displayed variable feeds three encoded channels.
- Heterogeneous vector: three displayed variables encode six parent channels;
  the child exposes three values and eight encoded channels.
- Network block: ordered parent states occupy `[0,2)` and `[2,4)`; its separate
  projected skip maps two input channels to two output channels.
- Editing parent geometry suppresses retained numeric spans until validation.

The actual browser passes with no JavaScript exceptions. SVG/PNG exports reuse
the rendered edge labels. Existing ancestry and hidden-channel views remain; this
slice does not claim complete preset/composition coverage or empirical inactivity.
No sampling, fitting, calibration or intervention algorithms changed. No default
suite cases were added. Combined integration checks remain pending.
