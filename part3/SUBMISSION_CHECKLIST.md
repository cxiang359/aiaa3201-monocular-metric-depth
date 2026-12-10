# Course submission checklist

The course calls for a 6–8 page CVPR-format PDF, public code with clear reproduction instructions, and one `depth_results.zip` with the side-by-side video and one depth-aware application. References are excluded from the page count. The course identifies posting to arXiv as optional.

| Item | Public evidence or location | Final course package |
| --- | --- | --- |
| Public code and README | [Part 3 entry point](README.md) · [reproduction](REPRODUCE.md) | Link this branch's Part 3 entry point from the report abstract while it hosts the final method |
| NYU evaluation and same-run baseline | [Official 654-image results](results/round4/nyu/summary.csv) · [method](e12d/) | Keep AbsRel, strict δ₁, and RMSE, and state the mask, input and metric units |
| Ablations, failure cases and efficiency | [Paired ablations](results/round4/paired_ablation.csv) · [three NYU case captions](demo/cases.csv) · [GPU timings](external/results/model_runtime.csv) | Add a method diagram, qualitative figures, and describe runtime and hardware |
| Course video | [Part 1B/2B video](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/part1b-2b/results/videos/part1b_2b_davis.mp4) | Include the 70 available official source frames, original rate, and fixed colour convention |
| Application | [Renderer and material description](demo/README.md) | Include the NYU background blur output in `depth_results.zip`; the extra E12d rollercoaster comparison is optional |
| Required readings and data/model credits | [Reference list](REFERENCES.md) | Cite course recommended papers and external models, datasets and code |

Part 1 and 2 remain indexed from the root README. The public branch keeps implementation and results. The group submits the report PDF and final `depth_results.zip` via Canvas.
