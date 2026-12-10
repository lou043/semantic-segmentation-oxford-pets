# Semantic Segmentation of Oxford-IIIT Pet Trimaps

## Abstract

This project compares several modern semantic-segmentation architectures on the Oxford-IIIT Pet trimap task. The evaluated models are a U-Net trained from scratch, U-Net with a pretrained ResNet-34 encoder, FPN with ResNet-34, DeepLabV3+ with ResNet-34, SegFormer-B0, and a no-pretraining U-Net/ResNet-34 ablation. The best result was obtained by pretrained U-Net/ResNet-34, with a test mIoU of **0.8181**, pixel accuracy of **0.9359**, and mean Dice of **0.8934**. Transfer learning was decisive: removing ImageNet initialization reduced mIoU from 0.8181 to 0.7311.

## 1. Problem and dataset

The task is three-class semantic segmentation of Oxford-IIIT Pet images. Each pixel is assigned to one of: pet, background, or border. The dataset was split deterministically into 3,312 training images, 368 validation images, and 3,669 test images. Images and masks were resized to 256x256. Training used random resized crops, horizontal flips, and color jitter; validation and test images used deterministic resizing. Masks used nearest-neighbor interpolation.

## 2. Compared methods

The experiments cover different segmentation design families:

1. **U-Net from scratch**: convolutional encoder-decoder baseline.
2. **U-Net + ResNet-34**: skip connections with ImageNet-pretrained encoder.
3. **FPN + ResNet-34**: multi-scale feature-pyramid decoder.
4. **DeepLabV3+ + ResNet-34**: atrous spatial-pyramid context and encoder-decoder refinement.
5. **SegFormer-B0**: hierarchical transformer encoder with lightweight segmentation head.
6. **U-Net + ResNet-34 without pretraining**: controlled transfer-learning ablation.

All models used the same data split, 256x256 resolution, three output classes, AdamW optimization, and a cosine learning-rate schedule. The primary metric is mean intersection-over-union (mIoU); pixel accuracy, mean Dice, class IoU, parameter count, and single-image inference speed are secondary measures.

## 3. Experimental results

| Model | Pretrained | Params (M) | Test mIoU | Pixel Acc. | Mean Dice | FPS (bs=1) | Train (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net + ResNet-34 | yes | 24.4 | **0.8181** | **0.9359** | **0.8934** | 65.3 | 38.8 |
| DeepLabV3+ + ResNet-34 | yes | 22.4 | 0.8147 | 0.9350 | 0.8909 | 47.7 | 40.1 |
| FPN + ResNet-34 | yes | 23.2 | 0.8146 | 0.9346 | 0.8909 | **69.7** | 34.3 |
| SegFormer-B0 | yes | **3.7** | 0.8130 | 0.9341 | 0.8897 | 116.2 | 237.1 |
| U-Net from scratch | no | 7.8 | 0.7376 | 0.8945 | 0.8388 | 48.6 | 62.6 |
| U-Net + ResNet-34 | no | 24.4 | 0.7311 | 0.8910 | 0.8337 | 65.2 | 39.1 |

Per-class IoU for the winning model was 0.8861 for pet, 0.9411 for background, and 0.6271 for border. The border class is the most difficult because it is thin and occupies substantially fewer pixels than the other classes.

## 4. Analysis

The pretrained U-Net/ResNet-34 model is the best overall model by test mIoU and mean Dice. Its advantage over the next two CNN models is small: 0.0034 mIoU over DeepLabV3+ and 0.0035 over FPN. FPN is the fastest model among the CNN models, while SegFormer-B0 is by far the smallest model. After completing all 15 epochs on MPS, SegFormer reached 0.8130 test mIoU and 116.2 images/s.

The transfer-learning ablation shows the largest practical conclusion. With the same U-Net/ResNet-34 architecture, ImageNet pretraining improved test mIoU by 0.0871 absolute and improved border IoU by 0.1210. This indicates that pretrained visual features are especially useful for the difficult boundary class.

## 5. Conclusion and selected model

The final selected algorithm is **U-Net with an ImageNet-pretrained ResNet-34 encoder**. It provides the highest segmentation accuracy in this comparison while retaining moderate size and inference speed. For an accuracy-first application, it is the recommended model. If latency is more important than the small accuracy difference, FPN + ResNet-34 is a reasonable alternative because it achieved 69.7 images/s and nearly the same mIoU.

## 6. Reproducibility and limitations

The experiment was initially executed on CPU because MPS was unavailable in the first runtime. The final SegFormer continuation was then completed on the laptop's MPS device. The completed runs and their checkpoints are stored under `runs/`, while aggregate tables and figures are under `results/`.

The generated figures are:

- `results/fig_miou_bar.png`: test mIoU comparison.
- `results/fig_training_curves.png`: training and validation curves.
- `results/fig_speed_vs_accuracy.png`: accuracy-speed trade-off.
- `results/fig_confusion_best.png`: normalized confusion matrix for the selected model.
- `results/fig_qualitative.png`: qualitative predictions on test images.

## References

1. O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” 2015.
2. L.-C. Chen et al., “Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation,” ECCV, 2018.
3. T.-Y. Lin et al., “Feature Pyramid Networks for Object Detection,” CVPR, 2017.
4. E. Xie et al., “SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers,” NeurIPS, 2021.
5. O. M. Parkhi et al., “Cats and Dogs,” CVPR, 2012. Oxford-IIIT Pet dataset.
