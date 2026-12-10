# Development and early experiments

- [Research log](../RESEARCH_LOG.md) gives the timeline and how the project moved from video scaling to single-image metric calibration.
- [DynamicReplica short-video pilot](video_pilot/REPORT.md) tests an oracle scale bound. It is an analysis of what is possible, not a deployed RGB-only method.
- [Single-image round 1](single_image/REPORT.md), [round 2](single_image/round2_cpu/REPORT.md) and [round 3](single_image/round3_cpu/REPORT.md) document tuning on 124 Sintel images, error analysis, variants, scores and preparation for the frozen run.
- [Round 4 and Round 5 results](../results/README.md) supply the formal comparisons. The different dataset scopes (including reused Sintel scenes) are identified there.

The historical source files and sample lists preserve the research record. Some early scripts were built around pre-staged local caches. The [public reproduction instructions](../REPRODUCE.md) are the entry point for a new environment.
