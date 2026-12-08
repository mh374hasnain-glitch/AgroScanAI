# AgroScan AI — Crop Disease Detection

A college-level Python project that classifies plant leaf images using transfer learning (MobileNetV2) and displays general educational plant-health guidance.

## 1. Requirements

- Windows laptop
- Python version compatible with the TensorFlow version you install (Python 3.11 or 3.12 is a practical starting point; verify current TensorFlow support)
- VS Code
- Internet connection for packages and dataset download
- 8 GB RAM recommended; CPU training works but may take time

## 2. Create a virtual environment (Windows)

Open a terminal in this project folder:

```bat
py --version
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py -3.12` is not available, install a TensorFlow-supported Python version first. Consult https://www.tensorflow.org/install.

## 3. Get the dataset

Recommended starting dataset: **PlantVillage**. It contains about 54,000 images in 38 healthy/disease categories across several crops.

Dataset documentation:
- TensorFlow Datasets: https://www.tensorflow.org/datasets/catalog/plant_village
- Mendeley Data download: https://data.mendeley.com/datasets/tywbtsjrjv/1
- Dataset paper: https://arxiv.org/abs/1511.08060

Download and extract the image dataset. Create this structure:

```text
CropDiseaseAI/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── PlantVillage/
│       ├── Apple___Apple_scab/
│       │   ├── image1.jpg
│       │   └── ...
│       ├── Apple___healthy/
│       ├── Tomato___Early_blight/
│       ├── Tomato___healthy/
│       └── ... other class folders ...
└── models/
```

Important: `PlantVillage` should directly contain one folder per class. Do not leave an extra nested folder level between `PlantVillage` and the class folders. Folder names become the class labels.

For your first test, you may use just a few classes (for example, tomato healthy, tomato early blight, and tomato late blight). For a broader project, use all classes. Make sure every selected class has enough images.

## 4. Train the model

With the virtual environment activated and the dataset in place:

```bat
python train_model.py
```

The training script uses an 80/20 training/validation split and saves:
- `models/crop_disease_model.keras`
- `models/class_names.json`

The first training run downloads MobileNetV2's pretrained ImageNet weights. CPU training can take a long time, especially with all classes. Start with a small subset if your laptop has limited memory or processing power.

## 5. Run the web application

```bat
python -m streamlit run app.py
```

Streamlit will print a local URL (usually http://localhost:8501). Open it in your browser.

## 6. Important project limitations

- PlantVillage is largely controlled-background imagery. A model may perform worse on real farm photos, unusual lighting, multiple leaves, or unfamiliar diseases.
- Validation images are drawn from the same dataset; this does not prove generalization to field conditions.
- Confidence scores are not guarantees of correctness.
- The displayed guidance is general educational guidance, not a verified diagnosis or pesticide recommendation. Confirm suspected diseases with local agricultural experts.
- For a stronger academic evaluation, add a separate, untouched test set and photos from different real-world conditions. Avoid near-duplicate images crossing dataset splits.
- Review the dataset's license and citation requirements before redistribution or public deployment.

## 7. Suggested future improvements

- Add a held-out test set and per-class precision/recall/F1/confusion matrix.
- Add a real-world image dataset such as PlantDoc for additional evaluation.
- Save prediction history to SQLite with user-controlled deletion.
- Link each disease class to reputable agricultural extension resources.
- Add a clear "uncertain / seek expert review" outcome.

## Academic reference

Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060. https://arxiv.org/abs/1511.08060
