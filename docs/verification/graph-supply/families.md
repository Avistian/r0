# Where the CPU time and memory went

## Graph mechanisms and filters

Each entry gives **median wall seconds / highest process RSS in MiB** at
512 columns. The [full measurements](mechanisms.csv) include tails, fit
times, rejections and a fifth diagnostic height of 10,240. The filters
include their own setup and operate on at most 4,096 labeled rows. Each
case ran in a fresh process in the production CPU profile. The high-water
mark includes the interpreter and imported libraries. Summing these peaks
would overcount shared memory.

| Operation | 4,096 | 10,000 | 25,000 | 60,000 |
| --- | ---: | ---: | ---: | ---: |
| graph disc | 1.115 / 740 | 1.570 / 758 | 2.168 / 789 | 5.249 / 854 |
| graph em | 1.789 / 747 | 2.570 / 752 | 3.784 / 780 | 9.011 / 854 |
| graph gp | 1.179 / 831 | 1.590 / 825 | 2.251 / 799 | 4.784 / 1,023 |
| graph lin | 0.970 / 739 | 1.279 / 749 | 1.375 / 783 | 3.240 / 843 |
| graph mlp | 1.171 / 769 | 1.512 / 785 | 1.607 / 812 | 4.615 / 886 |
| graph prod | 1.450 / 809 | 2.101 / 828 | 2.711 / 849 | 6.662 / 927 |
| graph quad | 1.533 / 809 | 2.118 / 832 | 2.817 / 888 | 7.120 / 939 |
| graph tree | 1.210 / 783 | 1.573 / 784 | 1.631 / 815 | 5.127 / 865 |
| filter oob-binary | 0.260 / 708 | 0.358 / 727 | 0.393 / 756 | 0.724 / 825 |
| filter oob-regression | 0.282 / 708 | 0.354 / 726 | 0.386 / 756 | 0.755 / 825 |
| filter routing-binary | 0.478 / 706 | 0.552 / 725 | 0.498 / 754 | 0.990 / 823 |
| filter routing-regression | 0.864 / 706 | 0.934 / 724 | 0.926 / 754 | 1.288 / 823 |
| kernel disc | 0.570 / 723 | 0.630 / 743 | 0.885 / 776 | 2.542 / 836 |
| kernel em | 0.818 / 741 | 1.020 / 743 | 1.675 / 771 | 4.261 / 853 |
| kernel gp | 0.500 / 721 | 0.532 / 738 | 0.621 / 774 | 1.479 / 838 |
| kernel lin | 0.521 / 713 | 0.537 / 722 | 0.683 / 769 | 1.702 / 837 |
| kernel mlp | 0.454 / 775 | 0.551 / 795 | 0.717 / 836 | 1.603 / 896 |
| kernel prod | 0.668 / 745 | 0.783 / 794 | 0.836 / 845 | 2.142 / 886 |
| kernel quad | 0.761 / 877 | 0.991 / 902 | 1.298 / 962 | 3.370 / 1,027 |
| kernel tree | 0.447 / 740 | 0.502 / 760 | 0.548 / 808 | 1.710 / 864 |

The graph rows force the mechanism in an entire sampled graph, including
its variable topology, calibration and emission. The kernel rows isolate
that mechanism on fixed shapes. The graph MLP sweep includes one
nonfinite refusal per height, visible in the [refusal log](profile-refusals.csv).
Use the production mixture for capacity planning. A forced mechanism can
cost a very different amount in an ordinary graph.

## Equal-weight admission at 4,096 × 512

The [isolated census](equal.csv) uses two addressed examples per family
and target type. The three numbers in the second column count admitted
regression, binary and four-class tasks out of two each. Peak RSS comes from all six census attempts. The other columns describe
the independent [live CPU trials](equal-delivery.csv) at the same shape.
Generated, admitted and delivered counts are distinct. A refusal costs time
even when it never reaches a learner.

| Family | Census R / B / 4 | Live median s | Peak MiB | Live attempts | Generated | Admitted | Delivered | Most frequent refusal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| analytic/composition | 0 / 0 / 0 | 13.215 | 1,024 | 78 | 78 | 1 | 1 | unpredictable |
| analytic/gp | 0 / 0 / 0 | 0.038 | 684 | 82 | 0 | 0 | 0 | ValueError |
| analytic/grouped | 2 / 0 / 0 | 0.215 | 842 | 80 | 80 | 21 | 21 | unpredictable |
| analytic/linear | 2 / 0 / 0 | 0.134 | 833 | 79 | 79 | 16 | 16 | unpredictable |
| analytic/periodic | 1 / 0 / 0 | 0.248 | 817 | 79 | 79 | 13 | 13 | unpredictable |
| analytic/polynomial | 1 / 1 / 2 | 0.307 | 845 | 76 | 76 | 25 | 25 | unpredictable |
| analytic/quadratic | 1 / 0 / 0 | 0.329 | 838 | 76 | 76 | 20 | 20 | unpredictable |
| analytic/radial | 1 / 0 / 0 | 0.417 | 817 | 81 | 81 | 15 | 15 | unpredictable |
| analytic/rff | 0 / 0 / 0 | 0.337 | 909 | 79 | 79 | 0 | 0 | unpredictable |
| analytic/sinusoidal | 1 / 0 / 0 | 0.379 | 898 | 77 | 77 | 6 | 6 | unpredictable |
| causal/forward | 1 / 0 / 0 | 0.874 | 839 | 76 | 42 | 15 | 15 | NumericalGenerationError |
| causal/layered | 2 / 0 / 1 | 0.915 | 910 | 84 | 84 | 42 | 39 | unpredictable |
| causal/redirection | 2 / 1 / 0 | 0.790 | 833 | 82 | 82 | 30 | 30 | unpredictable |
| fitted-tree/dt | 2 / 2 / 1 | 1.152 | 830 | 78 | 78 | 44 | 44 | missing_context_class |
| fitted-tree/extra_trees | 2 / 2 / 2 | 1.278 | 831 | 81 | 81 | 75 | 72 | missing_context_class |
| fitted-tree/gbdt | 2 / 2 / 2 | 1.431 | 843 | 79 | 79 | 79 | 76 | — |
| fitted-tree/rf | 2 / 2 / 2 | 1.240 | 833 | 77 | 77 | 71 | 69 | missing_context_class |
| graph/attachment | 2 / 1 / 1 | 1.447 | 923 | 77 | 64 | 38 | 37 | unpredictable |
| graph/disc | 1 / 1 / 0 | 2.118 | 872 | 76 | 58 | 37 | 37 | GenerationResourceError |
| graph/em | 1 / 1 / 0 | 0.931 | 851 | 85 | 49 | 4 | 4 | unpredictable |
| graph/gp | 0 / 0 / 0 | 1.375 | 897 | 81 | 58 | 14 | 14 | unpredictable |
| graph/lin | 1 / 2 / 2 | 1.643 | 868 | 76 | 67 | 48 | 48 | unpredictable |
| graph/mixed | 1 / 0 / 0 | 1.662 | 854 | 85 | 55 | 26 | 25 | GenerationResourceError |
| graph/mlp | 1 / 1 / 2 | 2.084 | 893 | 79 | 64 | 53 | 53 | unpredictable |
| graph/motif | 1 / 0 / 1 | 1.604 | 907 | 79 | 57 | 35 | 35 | unpredictable |
| graph/parents-extension | 0 / 1 / 0 | 1.053 | 879 | 77 | 32 | 16 | 15 | GenerationResourceError |
| graph/parents-mitra2 | 0 / 0 / 0 | 1.608 | 873 | 77 | 34 | 17 | 17 | GenerationResourceError |
| graph/parents-tabiclv2 | 1 / 0 / 0 | 1.367 | 916 | 80 | 36 | 18 | 18 | GenerationResourceError |
| graph/pipeline | 0 / 0 / 1 | 7.092 | 920 | 73 | 31 | 16 | 16 | GenerationResourceError |
| graph/prod | 0 / 0 / 0 | 0.520 | 835 | 76 | 16 | 3 | 3 | GenerationResourceError |
| graph/quad | 0 / 0 / 0 | 3.533 | 870 | 80 | 40 | 30 | 30 | ValueError |
| graph/source-i2 | 0 / 0 / 0 | 0.946 | 855 | 76 | 28 | 11 | 9 | GenerationResourceError |
| graph/tree | 1 / 0 / 1 | 0.683 | 961 | 83 | 56 | 26 | 26 | unpredictable |
| network/block-sparse | 2 / 0 / 0 | 0.672 | 818 | 81 | 81 | 17 | 16 | unpredictable |
| network/dense | 2 / 0 / 0 | 0.671 | 830 | 84 | 84 | 18 | 18 | unpredictable |
| network/gated | 2 / 0 / 0 | 1.173 | 831 | 79 | 79 | 9 | 8 | unpredictable |
| network/hyperprior | 2 / 0 / 0 | 0.685 | 840 | 81 | 81 | 15 | 14 | unpredictable |
| network/individual-sparse | 2 / 0 / 0 | 0.743 | 839 | 77 | 77 | 17 | 17 | unpredictable |
| network/irregular | 2 / 0 / 0 | 0.882 | 824 | 80 | 80 | 12 | 12 | unpredictable |
| network/mixed | 2 / 0 / 0 | 0.867 | 831 | 81 | 81 | 17 | 17 | unpredictable |
| network/residual | 2 / 1 / 2 | 0.901 | 832 | 76 | 76 | 20 | 20 | unpredictable |
| network/skip | 2 / 0 / 0 | 0.863 | 841 | 81 | 81 | 14 | 14 | unpredictable |
| tree/direct-forest | 2 / 2 / 2 | 0.105 | 829 | 81 | 81 | 38 | 38 | missing_context_class |
| tree/ensemble | 0 / 0 / 0 | 1.906 | 915 | 79 | 61 | 6 | 6 | unpredictable |
| tree/hard | 0 / 0 / 0 | 1.493 | 787 | 82 | 82 | 2 | 2 | unpredictable |
| tree/hard-pruned | 0 / 0 / 0 | 1.346 | 787 | 80 | 80 | 2 | 2 | unpredictable |
| tree/soft | 1 / 0 / 0 | 0.547 | 801 | 82 | 54 | 4 | 4 | unpredictable |
| tree/soft-pruned | 0 / 0 / 0 | 0.731 | 753 | 84 | 81 | 3 | 3 | unpredictable |

The exact analytic GP refuses a 4,096-row request under its 1,024-row
limit. It was never replaced with an approximate kernel. This is separate
from the GP mechanism in a graph. The RFF family generated full-width
tables but none reached the live CPU consumer. The live results therefore
support the **aggregate** Equal-weight share only. There is no guarantee of
equal delivered counts across families. The within-family success rates
include repeated attempts and are descriptive of this schedule.

See [the production method](method.md) for role accounting, screening and
the separation between raw generation, OOB filtering and model input.

## Follow-up on low analytic admission

To check whether RFF was impossible at this shape, the local CPU replay
used all 480 RFF addresses in the frozen Equal-weight selection log.
[The address list](rff-check.csv) contains the original active width and
verdict and each new verdict, wall time and process high-water mark. All
480 new tasks generated 512 varying features. Three regressions passed
at addresses 103287, 115986 and 119931. The remaining 477 failed the OOB
predictability screen. Median wall time was 0.814 s. Peak RSS was
494,964 KiB across the isolated processes.

The older narrow bank accepted 182 of the same 480 addresses. Both the
shape and the screening path change in this diagnostic. It does not
identify a causal width effect. The separate 480 exact analytic GP
addresses were already refused in the original bank.

Use the version at `01864e30b832ee481f4290a946d4484b76cec292`. In a
fresh single-thread CPU worker with the verified prior installed, apply
`equal.proposal(address)` and the same isolated census measurement to
each address in order, with a 1,690 MiB growth limit and 210 s timeout.
The SHA-256 digests of the original selection file and local measurement
stream are respectively
`26571c7253c24ee7b2f213e816f846668e0905d4892ecbe23ef6b277eb39665c`
and `43e70d94e39e8ee19bf6b415ca9e0832a2c9b6364deff19a5fc11e8b3230d3ca`.

## Repeat at the later CPU revision

The [fresh local profile](recent-times.csv) covers four addresses per
cell at all five heights. It completes 160 kernel calls and 80 filter
calls. Of 160 full graph calls, 155 produced tables and five explicitly
refused. No measurement was left incomplete. No calibration or filter
fit exceeded 4,096 rows. The [paired checks](recent-comparison.csv)
at the same heights include eight mechanisms and the default sampler.
All 170 jointly generated tables matched exactly, with no numerical
difference in the per-column or target tests. The remaining ten were
matched refusals. Both versions admitted 93, with no changes of decision.

The [4,096 × 512 Equal-weight repeat](recent-equal.csv) includes six
addresses per family, two for each of regression, binary and multiclass.
It produced 232 tables, refused 56 before completion of generation,
admitted 94 of the 232 and left no incomplete rows. Only 36 of the 48
families had an admission **in these six attempts**. The wider search
reported above found admissions for 46 of 48 families. Those are two
different denominators. An observed zero in this small sample is weak
evidence of impossibility. The exact GP row limit is an explicit exception.

The [local v5 to v6 comparison](recent-changes.csv) had identical raw
hashes, status and disposition at all comparable addresses. Keeping v5
but [changing the host](equal-hosts.csv) changed 110 of 232 raw hashes.
The regression proposal for `graph/em` at seed 366, index 231, passed
on the production host and was identified as an affine recoding on
the local machine. This was the only decision change in 288 attempts,
95 admissions versus 94. Host and library effects are confounded. Do
not combine the speed records to estimate a code speedup.

[Input digests](recent-inputs.csv) bind the measurements. The [comparison
program](verify_width.py) checks the source packet, dimensions, addresses
and coverage before aggregation. Each local trial used one CPU worker
with one math thread. The host was shared during the measurements.
[The original production profile](mechanisms.csv) remains the reference
for on-provider times.
