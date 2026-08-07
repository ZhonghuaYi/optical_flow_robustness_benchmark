# optical_flow_robustness_benchmark
Official repository for "Benchmarking the Robustness of Optical Flow Estimation to Corruptions"

## Representative benchmark samples

For convenient inspection without downloading the complete materialized
benchmarks, we provide a versioned representative subset of KITTI-FC and
GoPro-FC on Hugging Face:

- [Dataset page (v1.0-review)](https://huggingface.co/datasets/Zhonghua/optical-flow-benchmark-samples/tree/v1.0-review)
- [Direct download: samples.zip](https://huggingface.co/datasets/Zhonghua/optical-flow-benchmark-samples/resolve/v1.0-review/samples.zip?download=true)

The archive contains 2,824 PNG files (3,056,793,671 bytes; approximately
2.85 GiB). It includes representative paired-frame samples for inspecting the
data layout and the visual effects of the available corruption-severity
settings. It is not a replacement for the complete benchmark evaluation
splits described below.

SHA-256:

```text
e6a4cd731a3b5429175042e78a8db95e2c7ced47a22b65c15ac0642fafd2be28  samples.zip
```

The applicable source-data attribution and redistribution conditions are
included with the dataset.

## Complete corruption demo

[![Animated preview of all KITTI-FC and GoPro-FC corruptions and severity levels](assets/ofb_corruption_demo_readme.webp)](https://huggingface.co/datasets/Zhonghua/optical-flow-benchmark-samples/resolve/v1.0-review/ofb_corruption_demo_web_h264.mp4)

The animated preview covers the complete 117-second sequence at a reduced
frame rate, rather than a selected subset. It presents clean inputs and
severity levels 1--5 for all 20 KITTI-FC corruptions and all 24
GoPro-FC-30FPS corruptions. Click the preview to play the web-compatible H.264
version with video controls.

- [Play the complete web-compatible demo](https://huggingface.co/datasets/Zhonghua/optical-flow-benchmark-samples/resolve/v1.0-review/ofb_corruption_demo_web_h264.mp4)
- [Download the full-resolution RGB lossless master](https://huggingface.co/datasets/Zhonghua/optical-flow-benchmark-samples/resolve/v1.0-review/ofb_corruption_demo_complete_rgb_lossless.mp4?download=true)
- [View the timestamp index](https://huggingface.co/datasets/Zhonghua/optical-flow-benchmark-samples/resolve/v1.0-review/ofb_corruption_demo_complete_index.csv)


## TODO
- [ ] Provide evaluate code for all models mentioned in the paper.
- [ ] Provide easy-to-use interface to evaluate optical flow models.
- [x] Provide representative low-disk-usage samples of KITTI-FC and GoPro-FC.


## Setup

### Dataset preparation

KITTI-FC can be downloaded from [OpenDataLab](https://openxlab.org.cn/datasets/kaedeaki/KITTI-FC/tree/main) (43.92GB).

GoPro-FC can be downloaded from [OpenDataLab](https://openxlab.org.cn/datasets/kaedeaki/GoPro-FC/tree/main), with 30FPS version (680.93GB) and 10FPS version (529.38GB).

Extract them into the `data` folder.

**Note1**: the corrupted data contains 'line_dropout', 'elastic_transform' and 'speckle_noise' three data folder, but they are not used in our benchmark.

**Note2**: the 'high_light' corrupted data is in 'brightness' folder, as it comes from the [image corruptions library](https://github.com/bethgelab/imagecorruptions).

### Enviroment setup

Use conda to create a enviroment from `env.yaml`:
```bash
conda env create -f env.yaml
```

## Usage

### Benchmark the optical flow model

Sample code to evaluate RAFT model in KITTI-FC and GoPro-FC are provided in `models/RAFT/benchmark.py` and `models/RAFT/benchmark_gopro.py`.
To evaluate more models, refer these code.

### Corrupted data generation

We provide sample code which are used to create KITTI-FC and GoPro-FC in `KITTI_corrupt.py` and `GoPro_corrupt.py`.


## Cite
```tex
@article{yi2024benchmarking,
  title={Benchmarking the Robustness of Optical Flow Estimation to Corruptions},
  author={Yi, Zhonghua and Shi, Hao and Jiang, Qi and Gao, Yao and Wang, Ze and Zhang, Yufan and Yang, Kailun and Wang, Kaiwei},
  journal={arXiv preprint arXiv:2411.14865},
  year={2024}
}
```
