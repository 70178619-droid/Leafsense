# LeafSense: plant disease detection in the browser

LeafSense identifies **62 plant conditions across 18 crops, fruits and vegetables** from a single leaf photo. A pre-trained vision model (Meta AI's DINOv2-small) runs entirely in the browser through ONNX Runtime Web, so photos never leave the device and no server or API key is needed.

**Live demo:** add your GitHub Pages link here after publishing (see *Deploy* below).

| Metric (held-out test set, 5,629 images) | Result |
| --- | --- |
| Disease accuracy when the plant is selected | **97.4%** |
| Top-1 accuracy with plant auto-detect | 97.4% |
| Top-3 accuracy with plant auto-detect | 99.8% |
| Plant identification accuracy | 99.9% |
| Macro F1 across 62 classes | 0.974 |

## Plants covered

| Plant | Group | Conditions | Test accuracy (plant known) |
| --- | --- | --- | --- |
| Corn (Maize) | Field crop | Cercospora / Gray Leaf Spot, Common Rust, Healthy, Northern Leaf Blight | 96.5% |
| Cotton | Field crop | Alternaria Leaf Spot, Bacterial Blight, Fusarium Wilt, Healthy, Verticillium Wilt | 96.0% |
| Rice | Field crop | Bacterial Leaf Blight, Brown Spot, Healthy, Leaf Blast, Leaf Scald, Sheath Blight | 91.2% |
| Soybean | Field crop | Healthy | 100.0% |
| Wheat | Field crop | Healthy, Leaf (Brown) Rust, Nitrogen Deficiency, Septoria Leaf Blotch, Stripe (Yellow) Rust | 95.1% |
| Apple | Fruit | Apple Scab, Black Rot, Cedar Apple Rust, Healthy | 99.4% |
| Blueberry | Fruit | Healthy | 100.0% |
| Cherry | Fruit | Healthy, Powdery Mildew | 100.0% |
| Grape | Fruit | Black Rot, Esca (Black Measles), Healthy, Leaf Blight (Isariopsis) | 99.5% |
| Mango | Fruit | Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy, Powdery Mildew, Sooty Mould | 99.9% |
| Orange | Fruit | Huanglongbing (Citrus Greening) | 100.0% |
| Peach | Fruit | Bacterial Spot, Healthy | 98.8% |
| Raspberry | Fruit | Healthy | 100.0% |
| Strawberry | Fruit | Healthy, Leaf Scorch | 100.0% |
| Bell Pepper | Vegetable | Bacterial Spot, Healthy | 100.0% |
| Potato | Vegetable | Early Blight, Healthy, Late Blight | 100.0% |
| Squash | Vegetable | Powdery Mildew | 100.0% |
| Tomato | Vegetable | Bacterial Spot, Early Blight, Healthy, Late Blight, Leaf Mold, Mosaic Virus, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus | 95.8% |

## How it works

1. **Pre-process:** resize the photo so its short side is 256 px, centre-crop to 224 × 224, and normalise with ImageNet statistics.
2. **Extract features:** DINOv2-small (int8 ONNX, 24 MB) outputs 257 tokens of 384 numbers each. The feature vector is the [CLS] token joined with the mean of the patch tokens (768 numbers).
3. **Classify:** a multinomial logistic regression trained on 20,054 images scores all 62 conditions. Plant probabilities are the sum of their conditions' probabilities. When the user picks a plant, only that plant's conditions are compared.
4. **Check:** the app warns if the photo is unlike the training data (cosine similarity to class prototypes below the 1st percentile of test images), if confidence is under 50%, or if the chosen and detected plants disagree.

## Repository layout

```
index.html, app.js            the web app (no build step)
model/dinov2-small-int8.onnx  pre-trained backbone (onnx-community/dinov2-small, quantised)
model/head.json               trained classifier, prototypes, disease guide, metrics
vendor/                       ONNX Runtime Web 1.20.1 (WebAssembly)
samples/                      20 sample images from the test set
training/                     extract.py, train.py, kb.py, samples.py, requirements.txt
results/                      results.json and evaluation figures
```

## Deploy on GitHub Pages

1. Create a new public repository and upload every file in this folder (keep the folder structure). All files are under GitHub's 100 MB limit.
2. In the repository, open **Settings → Pages**, set **Source** to *Deploy from a branch*, choose `main` and `/ (root)`, and save.
3. After a minute, the app is live at `https://<your-username>.github.io/<repository-name>/`.

To test locally: `python3 -m http.server 8000` in this folder, then open `http://localhost:8000`. Opening `index.html` directly from disk will not work, because browsers block loading the model from `file://` pages.

## Reproduce the training

```bash
cd training
pip install -r requirements.txt
python download.py            # downloads the 7 datasets from Hugging Face (about 5 GB)
python extract.py             # features for 25,683 images (about 55 min on 2 CPU cores)
python train.py               # classifier, metrics, figures, model/head.json
python samples.py             # sample images for the app
```

Each class is capped at 350 training and 100 test images (seed 42). MangoLeafBD's published split leaves whole classes out of training, so mango is re-split randomly with its own seed (43).

## Datasets

| Dataset | Plants | Licence |
| --- | --- | --- |
| [PlantVillage](https://huggingface.co/datasets/BrandonFors/Plant-Diseases-PlantVillage-Dataset) | 14 plants, 38 classes | CC0 |
| [MangoLeafBD](https://huggingface.co/datasets/AfiqN/mango-leaf-disease) | Mango | as published |
| [Rice Leaf Disease](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification) | Rice | as published |
| [Cotton Leaf Disease](https://huggingface.co/datasets/Project-AgML/cotton_leaf_disease_classification) | Cotton | CC BY-NC 4.0 |
| [Wheat N deficiency and leaf rust (IARI)](https://huggingface.co/datasets/InriaXagriscienceFM/bread_wheat_wheat_nitrogen_deficiency_and_leaf_rust_classifi) | Wheat | CC BY 4.0 |
| [Yellow-Rust-19](https://huggingface.co/datasets/InriaXagriscienceFM/bread_wheat_yellow_rust_19_wheat_classification) | Wheat | CC0 |
| [Wheat leaf, Ethiopia](https://huggingface.co/datasets/InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification) | Wheat | CC BY 4.0 |

Backbone: [DINOv2](https://github.com/facebookresearch/dinov2) (Apache-2.0), ONNX export from [onnx-community/dinov2-small](https://huggingface.co/onnx-community/dinov2-small). Runtime: [ONNX Runtime Web](https://onnxruntime.ai/) (MIT).

## Limitations

Most training images are clean, single-leaf photos (PlantVillage in particular is shot on a plain background), so accuracy on real field photos will be lower than the benchmark numbers. Five plants have only one condition in the data. Treatment guidance is general; confirm with a local agriculture expert and follow product labels.

## Licence

Code: MIT. Model weights and datasets keep their own licences (above).
