# Semantic segmentation comparison (Oxford-IIIT Pet) - PyTorch, Apple M1

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python check_env.py
    python train.py --model unet_resnet34 --smoke && python compare.py --smoke   # 1-min pipeline test
    bash run_all.sh                                                              # full experiment
    # outputs: runs/<model>/..., results/results.csv, results/*.png

    # If a run was interrupted after the Hugging Face model was cached, resume
    # without network access (use the saved epoch count for --epochs):
    HF_HUB_OFFLINE=1 python train.py --model segformer_b0 --epochs 11 --resume

    # The final comparison and report are in results/ and final_report.md.
