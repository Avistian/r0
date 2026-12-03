# Read mixture accounting in the explorer

Expand **Mixture accounting (optional)**, paste the complete coverage-plan JSON,
and choose **Inspect mixture accounting**. This works without generating a
preview. Planned quotas describe allocation, not completed tasks.

To inspect saved outcomes, enter the campaign directory relative to this
explorer's output folder. To inspect an online rank, paste the exact public
`OnlineCoverageStream.state_dict()` checkpoint. These are separate evidence
scopes: adding their counts would double-count overlapping work. Inspection does
not generate tasks, advance a cursor, resume a campaign or acknowledge training.

Read each count alongside its denominator. A source may be unassessed rather
than accepted. Rejected source attempts include retries; repeated runner
admissions are a different event. A committed artifact does not prove that
training consumed it. Consumption is a structurally validated checkpoint claim,
not an independent observation of a model update. The global scheduled prefix
also differs from the candidates acknowledged by a particular rank.

Queue and cache events are unavailable in these artifacts. Pending outcomes are
not relabelled as a live queue. Declared recipe, construction and source-policy
versions are shown where retained; absent metadata stays absent.

Download **mixture-accounting.json** to keep the exact reports and evidence scope.
Large integer task addresses retain their exact representation. The explorer
bounds campaign inspection and confines reads to its output directory.
