# MSFAtt-SegNet

**MSFAtt-SegNet: A Multi-Scale Feature Extraction and Attention-Based SegNet Model for Optic Disc and Cup Segmentation**

MSFAtt-SegNet is a SegNet-inspired encoder–decoder network for joint optic disc (OD) and optic cup (OC) segmentation in retinal fundus images. The implementation in this repository uses parallel multi-scale convolution branches and decoder-based spatial attention to produce both segmentation maps in a single forward pass.

## Highlights

- **Joint OD/OC segmentation:** one model predicts the optic disc and optic cup simultaneously.
- **Multi-scale feature extraction (MSFE):** parallel `3×3`, `5×5`, and `7×7` convolution branches; their outputs are fused by element-wise addition.
- **Decoder spatial attention:** attention coefficients are learned from decoder features and applied to the upsampled feature map.
- **CLAHE preprocessing:** local contrast enhancement is applied to the lightness channel in LAB color space.
- **Single grayscale annotation support:** the original three-level mask is converted into two binary training targets.
- **Combined-mask export:** predictions can be saved as a single-channel grayscale mask.

## Architecture

The network accepts an RGB fundus image of shape `1280 × 1280 × 3` and produces a two-channel probability map of shape `1280 × 1280 × 2`.

The two output channels are:

| Channel | Target | Meaning |
|---|---|---|
| 0 | OD | Complete optic disc region, including the optic cup |
| 1 | OC | Optic cup region only |

The model contains four encoder stages and four decoder stages. Each MSFE module has three parallel convolutional branches with 16 filters per branch. The branch outputs are added, retaining a 16-channel feature representation. Decoder stages perform upsampling, spatial attention, and MSFE. The final `1×1` convolution has two filters with sigmoid activation.

No encoder-to-decoder skip connections are used in this implementation.

## Dataset and annotation format

The notebook is configured for the **REFUGE** retinal fundus dataset. The accompanying study describes 1,200 images divided into 400 training, 400 validation, and 400 testing images. Use the same non-overlapping split and corresponding image/mask pairs when reproducing those experiments.

The code expects this directory layout:

```text
dataset/
├── train/
│   ├── images/
│   └── masks/
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

Each image and its mask must have the same filename stem (the extension may differ). Supported extensions are `.png`, `.jpg`, `.jpeg`, `.tif`, and `.tiff`.

### Original mask labels

The implementation expects a single-channel grayscale annotation with these values:

| Pixel value | Region |
|---:|---|
| `255` | Background |
| `0` | Optic disc rim (disc excluding cup) |
| `127` or `128` | Optic cup |

The mask is converted into two binary targets:

- **OD target (channel 0):** pixels labelled `0`, `127`, or `128` (the complete disc, including the cup).
- **OC target (channel 1):** pixels labelled `127` or `128` (cup only).

Masks are resized using nearest-neighbour interpolation to preserve label values.

> **Important:** Check the label values in your copy of the dataset before training. If its annotation convention differs, update `BACKGROUND`, `OD_RIM`, `OC_VALUES`, and the target conversion in `preprocess_mask()` accordingly.

## Preprocessing

For each fundus image, the notebook performs the following steps:

1. Resize to `1280 × 1280`.
2. Convert the OpenCV BGR image to LAB color space.
3. Apply CLAHE to the L (lightness) channel using `clipLimit=2.0` and `tileGridSize=(8, 8)`.
4. Merge the enhanced L channel with the original a and b channels.
5. Convert to RGB and normalize pixel values to `[0, 1]`.

## Installation

Python 3 with TensorFlow, OpenCV, and NumPy is required. Install the dependencies with:

```bash
pip install tensorflow opencv-python numpy
```

The notebook was authored for a Kaggle-style environment. TensorFlow and the required packages may already be available in that environment.

## Configuration

Open `MSFAtt_SegNet.ipynb` and check the configuration cell before running:

```python
HEIGHT = 1280
WIDTH = 1280
FILTERS = 16

BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 0.001
THRESHOLD = 0.5

DATASET_DIR = Path("/kaggle/working/dataset")
OUTPUT_DIR = Path("/kaggle/working/msfatt_results")
```

Change `DATASET_DIR` and `OUTPUT_DIR` to locations available in your environment. The configured batch size may require substantial GPU memory because the input images are high resolution; reduce it if you encounter out-of-memory errors.

## Training

1. Arrange the dataset using the directory structure above.
2. Verify the image/mask filename pairing and grayscale label values.
3. Update `DATASET_DIR` and, if needed, the training configuration.
4. Run all cells in `MSFAtt_SegNet.ipynb`.

The notebook creates TensorFlow datasets for `train`, `val`, and `test`. Training uses:

- Optimizer: Adam
- Learning rate: `0.001`
- Loss: binary cross-entropy applied to both output channels
- Batch size: `8`
- Maximum epochs: `100`
- Checkpoint selection: highest validation mean Dice (`val_mean_dice`)

The best weights are saved to:

```text
msfatt_results/best_msfaatt_segnet.weights.h5
```

After training, the notebook reloads the best checkpoint and evaluates the test set.

## Prediction and output masks

The prediction function `predict_combined_mask(image_path)` accepts a fundus image path and returns a combined grayscale mask.

The two probability channels are thresholded at `0.5`. To maintain anatomical consistency, the predicted optic disc is formed as the union of the predicted disc channel and the predicted cup channel.

The exported grayscale mask uses:

| Pixel value | Region |
|---:|---|
| `255` | Background |
| `0` | Optic disc rim |
| `127` | Optic cup |

Test predictions are written to:

```text
msfatt_results/
└── combined_masks/
    ├── <image_stem>_combined.png
    └── ...
```

## Evaluation metrics

The notebook reports the following overlap metrics separately for OD and OC:

- **Dice coefficient**
- **Jaccard index (Intersection over Union)**

It also reports binary cross-entropy loss and the configured channel-wise/mean overlap metrics during model evaluation. The final combined-mask evaluation applies the same cup-in-disc inclusion rule used when exporting predictions.

## Reported results

The accompanying manuscript reports the following REFUGE test-set results for the proposed model:

| Structure | Dice | Jaccard |
|---|---:|---:|
| Optic cup | 0.9665 (96.65%) | 0.9399 (93.99%) |
| Optic disc | 0.9870 (98.70%) | 0.9743 (97.43%) |

The manuscript also reports a mean absolute cup-to-disc ratio estimation error of `0.031` and cross-dataset ORIGA Dice scores of `0.9358` for the optic cup and `0.9516` for the optic disc.

**Reproducibility note:** these are results reported in the manuscript, not guaranteed outputs from every run. The supplied notebook implements the REFUGE training/evaluation pipeline. The notebook does not, by itself, provide a complete ORIGA evaluation pipeline or guarantee that the manuscript's reported split, hardware, random state, and results will be reproduced exactly.

## Repository contents

```text
.
├── MSFAtt_SegNet.ipynb
└── README.md
```

Add your dataset separately according to its licence and access terms; it is not included in this repository.

## Citation

If you use this work, please cite the associated manuscript:

> Tanishq Soni, Sheifali Gupta, Mudassir Khan, Abdulatif Alabdultif, Sapna Juneja, Deepali Gupta, and Aniruddha Deka. **MSFAtt-SegNet: A Multi-Scale Feature Extraction and Attention-Based SegNet Model for Optic Disc and Cup Segmentation.** *Computer Modeling in Engineering & Sciences*, 2026. DOI: `10.32604/cmes.2026.000000`.

The DOI shown above is the placeholder DOI present in the supplied manuscript file. Replace it with the final DOI once one is assigned.

## License

No software license is specified in the supplied notebook. Add a `LICENSE` file before distributing the code if you intend to grant reuse permissions. The manuscript states that the paper is distributed under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence; that statement should not automatically be treated as the software-code licence.
