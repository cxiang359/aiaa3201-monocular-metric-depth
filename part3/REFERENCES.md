# References

## Course reading list

1. Hirschmüller. *Stereo Processing by Semiglobal Matching and Mutual Information*. IEEE TPAMI, 2008. [DOI](https://doi.org/10.1109/TPAMI.2007.1166)
2. Geiger, Lenz and Urtasun. *Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite*. CVPR, 2012. [Benchmark and paper](https://www.cvlibs.net/datasets/kitti/)
3. Ranftl, Bochkovskiy and Koltun. *Vision Transformers for Dense Prediction*. ICCV, 2021. [Paper](https://arxiv.org/abs/2103.13413)
4. Yang et al. *Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data*. CVPR, 2024. [Paper](https://arxiv.org/abs/2401.10891)
5. Yang et al. *Depth Anything V2*. NeurIPS, 2024. [Paper](https://arxiv.org/abs/2406.09414)
6. Piccinelli et al. *UniDepth: Universal Monocular Metric Depth Estimation*. CVPR, 2024. [Paper and code](https://github.com/lpiccinelli-eth/UniDepth)
7. Bochkovskiy et al. *Depth Pro: Sharp Monocular Metric Depth in Less Than a Second*. ICLR, 2025. [Paper](https://arxiv.org/abs/2410.02073)
8. Piccinelli et al. *UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler*. 2025. [Paper](https://arxiv.org/abs/2502.20110)
9. Teed and Deng. *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*. ECCV, 2020. [Paper](https://arxiv.org/abs/2003.12039)
10. Chen et al. *Video Depth Anything: Consistent Depth Estimation for Super-Long Videos*. CVPR, 2025. [Paper and code](https://github.com/DepthAnything/Video-Depth-Anything)

## Pretrained models and benchmarks used in Part 3

- [Depth Pro 2 paper](https://arxiv.org/abs/2611.26603) · [Apple implementation](https://github.com/apple-aiml-research/ml-depth-pro-2). Depth Pro 2-H and its focal estimator give the main baseline.
- [MoGe-2 paper](https://arxiv.org/abs/2507.02546) · [MoGe implementations](https://github.com/microsoft/MoGe). The ViT-L model supplies the second estimate for the depth ratio.
- [MetricAnything paper](https://arxiv.org/abs/2601.22054) · [Student-PointMap implementation](https://github.com/metric-anything/metric-anything/tree/616a5e6762f5fc40d1a4ef990fee04c800532f59/models/student_pointmap). Used for the focal ratio and alternate pixel predictions.
- [utils3d](https://github.com/EasternJournalist/utils3d). Geometry dependency of the MoGe family.
- Silberman et al. *Indoor Segmentation and Support Inference from RGBD Images*. ECCV, 2012. [NYU Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html).
- Butler et al. *A Naturalistic Open Source Movie for Optical Flow Evaluation*. ECCV, 2012. [MPI Sintel](https://sintel.is.tue.mpg.de/) · [public depth labels](https://sintel.is.tue.mpg.de/depth).
- Vasiljevic et al. *DIODE: A Dense Indoor and Outdoor DEpth Dataset*. [Project and data](https://diode-dataset.org/).
- Uhrig et al. *Sparsity Invariant CNNs*. 3DV, 2017. [KITTI Depth Prediction](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction).
- Schöps et al. *A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos*. CVPR, 2017. [ETH3D](https://www.eth3d.net/).
- Karaev et al. *DynamicStereo: Consistent Dynamic Depth from Stereo Videos*. CVPR, 2023. [DynamicReplica source](https://github.com/facebookresearch/dynamic_stereo).
- [Rollercoaster asset distributed with Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything/tree/main/assets/example_videos). Used as directed by the course for qualitative comparison.

Model weights, pretrained source versions and dataset preparation are documented in [REPRODUCE.md](REPRODUCE.md). Use the upstream license and usage terms for those assets.
