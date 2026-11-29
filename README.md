# 🧬 Malaria Cell Classification with Transfer Learning

Classifies microscope images of blood cells as **Parasitized** (infected with the malaria parasite) or **Uninfected**, using a pretrained **MobileNetV2** network in TensorFlow/Keras.

The whole pipeline lives in one notebook: [`cell-classification.ipynb`](cell-classification.ipynb), built to run on Kaggle.

## Dataset

[Malaria Cell Images](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria) (NIH / Lister Hill National Center): **27,558** segmented red-blood-cell images, perfectly balanced (13,779 Parasitized and 13,779 Uninfected).

On Kaggle, add the dataset as `cell-images`. The class folders are at:

```
/kaggle/input/cell-images/cell_images/cell_images/
├── Parasitized/
└── Uninfected/
```

## Approach

1. **Exploration**: count the images per class and visualize samples.
2. **Data pipeline**: `image_dataset_from_directory`, images resized to 224×224, a 70/30 split, and the 30% halved into validation and test sets.
3. **Model**: MobileNetV2 pretrained on ImageNet with the base frozen, then
   `Rescaling → MobileNetV2 → GlobalAveragePooling → Dense(128, ReLU) → Dropout(0.5) → Dense(1, sigmoid)`
4. **Training**: Adam with binary cross-entropy for 15 epochs, plotting the accuracy and loss curves.
5. **Evaluation**: test accuracy, classification report and confusion matrix.
6. **Augmented variant**: `ImageDataGenerator` with rotation, shifts, shear, zoom and flips.
7. **Export**: the model is saved as `parasite_classifier_mobilenetv2.keras`.

## Results

> An earlier version of the notebook pointed at the wrong folder, so Keras saw only **one class** and reported a meaningless 100% accuracy. This is now fixed and the stale outputs were cleared. Re-run the notebook to get real metrics. Published results with this dataset are typically around 95–97% accuracy.

## Run it

**On Kaggle (recommended):** create a notebook, add the *cell-images* dataset, enable a GPU, and **Run All**.

**Locally:**

```bash
pip install -r requirements.txt
# download the dataset and put Parasitized/ and Uninfected/ under ./cell_images/
jupyter notebook cell-classification.ipynb
```

Then set `base_dir` in the first code cell to `cell_images`.

## Tech

Python · TensorFlow / Keras · scikit-learn · OpenCV · NumPy · pandas · Matplotlib · Seaborn
