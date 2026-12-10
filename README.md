# Semantic segmentation comparison on Oxford-IIIT Pet

This project compares U-Net, FPN, DeepLabV3+, and SegFormer-B0 for three-class
semantic segmentation of pet, background, and border pixels.

## Environment

- Apple MacBook Pro with M1 chip and 8 GB unified memory
- macOS
- Python 3.9.6
- PyTorch 2.8.0
- torchvision 0.23.0
- segmentation-models-pytorch 0.5.0
- Transformers 4.57.6

## Setup

```bash
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python check_env.py
```

Download the Oxford-IIIT Pet images and annotations into `data/oxford-iiit-pet/`.
The official dataset is available at <https://www.robots.ox.ac.uk/~vgg/data/pets/>.

## Reproduce the experiments

Run the short smoke test first:

```bash
python train.py --model unet_resnet34 --smoke
python compare.py --smoke
```

Run the full comparison:

```bash
bash run_all.sh
```

The full experiment uses a fixed seed-42 split, 256x256 inputs, 15 epochs,
AdamW, cosine learning-rate decay, and cross-entropy plus soft Dice loss.
The main models use ImageNet-pretrained encoders. SegFormer-B0 was evaluated
on the M1 GPU but trained on CPU because its backward pass initially failed on
the available MPS runtime.

## Outputs

- `runs/`: checkpoints and training histories; excluded from GitHub because of size
- `results/results.csv`: test metrics and efficiency measurements
- `results/*.png`: figures used in the report
- `final_report.md`: concise report summary
- `Segmentation_Final_Report.docx`: final report

The best test mIoU is obtained by U-Net with a pretrained ResNet-34 encoder
(0.8181). SegFormer-B0 is the smallest and fastest model in the comparison.
