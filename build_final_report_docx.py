from pathlib import Path
import csv
import shutil

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path('/Users/macm1/Desktop/seg_project')
TEMPLATE = Path('/Users/macm1/Desktop/Final report template.docx')
OUT = ROOT / 'Final_report_semantic_segmentation.docx'


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn('w:shd'))
    if shd is None:
        shd = OxmlElement('w:shd')
        tc_pr.append(shd)
    shd.set(qn('w:fill'), fill)


def set_cell_text(cell, text, bold=False, color=None, size=8.5):
    cell.text = ''
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(str(text))
    r.bold = bold
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = RGBColor(*color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_caption(doc, text):
    p = doc.add_paragraph(style='Caption')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(text)
    return p


def add_body(doc, text):
    return doc.add_paragraph(text, style='Body Text')


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(text, style='List Paragraph' if level == 1 else 'Heading 2')
    p.paragraph_format.keep_with_next = True
    return p


def clear_body_keep_section(doc):
    body = doc._element.body
    sect = body.sectPr
    for child in list(body):
        if child is not sect:
            body.remove(child)


def add_results_table(doc, rows):
    headers = ['Model', 'Pretrained', 'Params (M)', 'mIoU', 'Pixel Acc.', 'mDice', 'FPS', 'Best epoch']
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    for i, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], h, bold=True, color=(255, 255, 255), size=7.5)
        set_cell_shading(table.rows[0].cells[i], '4472C4')
    for idx, row in enumerate(rows):
        vals = [row['Model'], row['Pretrained'], row['Params (M)'], row['mIoU'], row['Pixel Acc'],
                row['mDice'], row['FPS (bs=1)'], row['Best epoch']]
        cells = table.add_row().cells
        for i, v in enumerate(vals):
            set_cell_text(cells[i], v, size=7.5)
            if idx % 2 == 1:
                set_cell_shading(cells[i], 'EAF2F8')
    add_caption(doc, 'Table 1: Comparison of the evaluated semantic-segmentation models on the test set.')
    return table


def main():
    rows = list(csv.DictReader((ROOT / 'results' / 'results.csv').open()))
    # results.csv is already sorted by test mIoU.
    compact = []
    names = {
        'unet_resnet34': 'U-Net + ResNet-34',
        'deeplabv3plus_resnet34': 'DeepLabV3+ + ResNet-34',
        'fpn_resnet34': 'FPN + ResNet-34',
        'segformer_b0': 'SegFormer-B0',
        'unet_scratch': 'U-Net (scratch)',
        'unet_resnet34_noprt': 'U-Net + ResNet-34 (no pretraining)',
    }
    for r in rows:
        compact.append({
            'Model': names.get(r['Model'], r['Model']),
            'Pretrained': r['Pretrained'],
            'Params (M)': f"{float(r['Params (M)']):.1f}",
            'mIoU': f"{float(r['mIoU']):.4f}",
            'Pixel Acc': f"{float(r['Pixel Acc']):.4f}",
            'mDice': f"{float(r['mDice']):.4f}",
            'FPS (bs=1)': f"{float(r['FPS (bs=1)']):.1f}",
            'Best epoch': r['Best epoch'],
        })

    doc = Document(str(TEMPLATE))
    clear_body_keep_section(doc)

    # Preserve the supplied template's styles and page setup.
    p = doc.add_paragraph('Semantic Segmentation Model Comparison on the Oxford-IIIT Pet Dataset', style='paper title')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph('[Student Name]', style='MDPI_1.3_authornames')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph('Student Project Report', style='Normal (Web)')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph('Semantic Segmentation / Computer Vision', style='Normal (Web)')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph('')

    p = doc.add_paragraph(style='Abstract')
    r = p.add_run('Abstract: ')
    r.bold = True
    p.add_run('This project evaluates several semantic-segmentation architectures on the Oxford-IIIT Pet trimap dataset. Six experiments compare a U-Net trained from scratch, U-Net with a pretrained ResNet-34 encoder, FPN, DeepLabV3+, SegFormer-B0, and a no-pretraining ablation. The best test result is obtained by pretrained U-Net with ResNet-34, achieving an mIoU of 0.8181, pixel accuracy of 0.9359, and mean Dice of 0.8934. Transfer learning improves mIoU by 0.0871 compared with the same architecture without ImageNet initialization. The experiments also show that SegFormer-B0 provides a strong accuracy-to-parameter trade-off, while FPN provides the highest CNN inference speed.')
    p = doc.add_paragraph(style='Keywords')
    r = p.add_run('Keywords: ')
    r.bold = True
    p.add_run('semantic segmentation; Oxford-IIIT Pet; U-Net; DeepLabV3+; FPN; SegFormer; transfer learning; mIoU')

    add_heading(doc, 'Introduction')
    add_body(doc, 'Semantic segmentation assigns a class label to every image pixel and is widely used in autonomous systems, medical imaging, robotics, and image editing. Compared with image classification, segmentation must identify both the object category and its exact spatial extent. This project focuses on pet foreground, background, and boundary segmentation using the Oxford-IIIT Pet dataset.')
    add_body(doc, 'The aim is to compare representative convolutional and transformer-based models under a common experimental protocol, identify the most accurate algorithm, and analyze the trade-off between accuracy, model size, and inference speed. The evaluated architectures are based on established encoder-decoder, multi-scale, atrous-convolution, and hierarchical-transformer designs [1-5].')

    add_heading(doc, 'Related Work')
    add_body(doc, 'U-Net introduced the encoder-decoder structure with skip connections that preserve spatial detail during upsampling [1]. Feature Pyramid Networks combine features from multiple resolutions and are effective when objects vary in scale [2]. DeepLabV3+ uses atrous convolution and an atrous spatial pyramid to capture context at multiple receptive-field sizes while refining object boundaries [3]. SegFormer combines a hierarchical transformer encoder with a lightweight decoder and is designed for efficient semantic segmentation [4].')
    add_body(doc, 'This project uses these model families as complementary baselines. U-Net represents a strong spatial-detail baseline, FPN emphasizes multi-scale fusion, DeepLabV3+ emphasizes context, and SegFormer represents a modern transformer approach. ImageNet-pretrained ResNet-34 encoders are also compared with random initialization to measure the value of transfer learning.')

    add_heading(doc, 'Proposed Experimental Method')
    add_heading(doc, 'Dataset and preprocessing', level=2)
    add_body(doc, 'The Oxford-IIIT Pet dataset contains pet images with trimap segmentation masks [5]. Masks were converted to three classes: pet, background, and border. A fixed random seed of 42 was used to create a reproducible split of 3,312 training images, 368 validation images, and 3,669 test images. Images were resized to 256x256 pixels. Training used random resized crops, horizontal flips, and color jitter; validation and test images used deterministic resizing. ImageNet mean and standard deviation were used for normalization.')
    add_heading(doc, 'Models and training protocol', level=2)
    add_body(doc, 'The models were trained with cross-entropy plus soft Dice loss, AdamW optimization, weight decay of 1e-4, and cosine-annealed learning rates. The main experiments used 15 epochs and selected the checkpoint with the best validation mIoU. All models produced three-class logits at the input resolution. In addition to accuracy, the experiment recorded parameter count, training time, and single-image inference speed.')
    add_body(doc, 'The final SegFormer continuation completed epochs 12-15 on Apple MPS after an MPS-specific tensor-contiguity fix. All six final comparison runs therefore report a best epoch of 15.')

    add_heading(doc, 'Experimental Results')
    add_results_table(doc, compact)
    add_body(doc, 'The pretrained U-Net with ResNet-34 is the best model by test mIoU at 0.8181. DeepLabV3+ and FPN are close behind at 0.8147 and 0.8146, respectively. SegFormer-B0 achieves 0.8130 mIoU with only 3.7 million parameters, making it the most compact model. FPN is the fastest CNN model at 69.7 images per second, while the final MPS SegFormer measurement reaches 116.2 images per second in the recorded batch-one benchmark.')
    add_body(doc, 'For the selected U-Net model, class IoU values are 0.8861 for pet, 0.9411 for background, and 0.6271 for border. The border class is the most difficult because it is thin and occupies fewer pixels than the other classes.')

    fig_specs = [
        ('fig_miou_bar.png', 'Figure 1: Test mIoU comparison across all evaluated models.'),
        ('fig_training_curves.png', 'Figure 2: Training loss, validation loss, and validation mIoU curves.'),
        ('fig_speed_vs_accuracy.png', 'Figure 3: Accuracy-speed trade-off; bubble size represents parameter count.'),
        ('fig_confusion_best.png', 'Figure 4: Normalized confusion matrix for the best U-Net + ResNet-34 model.'),
        ('fig_qualitative.png', 'Figure 5: Qualitative segmentation predictions on test images.'),
    ]
    for fname, caption in fig_specs:
        path = ROOT / 'results' / fname
        if path.exists():
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run()
            width = Inches(6.6 if fname != 'fig_confusion_best.png' else 3.6)
            run.add_picture(str(path), width=width)
            add_caption(doc, caption)

    add_heading(doc, 'Discussion')
    add_body(doc, 'The comparison indicates that pretrained visual representations are more important than decoder choice for this dataset. The pretrained U-Net improves test mIoU by 0.0871 over the same U-Net/ResNet-34 architecture without pretraining. It also improves border IoU by 0.1210, suggesting that transfer learning provides useful low-level and mid-level features for boundary localization.')
    add_body(doc, 'The accuracy gap among the three strongest pretrained CNN models is small. U-Net has the highest mIoU and mean Dice, FPN has the highest CNN speed, and DeepLabV3+ provides a competitive context-aware alternative. SegFormer-B0 is attractive when parameter count matters: it uses approximately one-sixth the parameters of U-Net + ResNet-34 while remaining within 0.0051 mIoU of the winner. Its recorded training time was higher because the transformer was initially run on CPU before the final MPS continuation.')

    add_heading(doc, 'Conclusion and Future Work')
    add_body(doc, 'The final selected algorithm is U-Net with an ImageNet-pretrained ResNet-34 encoder. It achieved the highest test mIoU, pixel accuracy, and mean Dice in the controlled comparison. The main finding is that transfer learning substantially improves segmentation quality, especially for the thin border class. FPN + ResNet-34 is a practical speed-oriented alternative, while SegFormer-B0 is the most parameter-efficient option.')
    add_body(doc, 'Future work could include longer training with early stopping, a dedicated boundary-aware loss, class-balanced weighting, higher-resolution inputs, and repeated runs with multiple random seeds. These extensions would help determine whether the small differences among the strongest pretrained models are statistically stable.')

    add_heading(doc, 'Reproducibility and Limitations')
    add_body(doc, 'The code, configurations, checkpoints, tables, and figures are stored in the project directory. The experiment is reproducible with the supplied requirements and the commands documented in README.md. The primary limitation is that the runtime changed from CPU to Apple MPS during the SegFormer continuation because MPS was initially unavailable. The final metrics are nevertheless based on the completed 15-epoch checkpoint and the same dataset split and evaluation procedure.')

    doc.add_paragraph('References', style='Heading 5')
    refs = [
        '[1] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” MICCAI, 2015.',
        '[2] T.-Y. Lin et al., “Feature Pyramid Networks for Object Detection,” CVPR, 2017.',
        '[3] L.-C. Chen et al., “Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation,” ECCV, 2018.',
        '[4] E. Xie et al., “SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers,” NeurIPS, 2021.',
        '[5] O. M. Parkhi et al., “Cats and Dogs,” CVPR, 2012. Oxford-IIIT Pet dataset.',
    ]
    for ref in refs:
        doc.add_paragraph(ref, style='references')

    doc.core_properties.title = 'Semantic Segmentation Model Comparison on the Oxford-IIIT Pet Dataset'
    doc.core_properties.subject = 'Comparison of semantic segmentation models'
    doc.core_properties.author = '[Student Name]'
    doc.save(str(OUT))
    print(OUT)


if __name__ == '__main__':
    main()
