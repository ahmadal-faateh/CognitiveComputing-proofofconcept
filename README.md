# SortWise AI: Phase 2 Proof of Concept

SCSE3103 Cognitive Computing, Group 1. This repository holds the proof of concept for the Phase 2 design report (Section 7.0). It shows that the core of the design works before Phase 3:

- **Stage A** (material): an ImageNet-pretrained MobileNetV3-Large backbone (Howard et al., 2019), kept frozen, with the Stage A head from Table 3.2, trained for 5 epochs (Phase 1 in Table 3.3).
- **Baselines**: HOG + linear SVM, and a majority-class predictor.
- **Stage B** (contamination): a binary Clean/Contaminated head trained on synthetic stains.
- **Decision rules** R2 to R5 (Table 3.4), **Grad-CAM** heatmaps (Selvaraju et al., 2017), and **CPU time per image** (NFR1).

## Results (test split, 380 images)

| Check | Result | Target |
|---|---|---|
| Stage A accuracy (macro-F1) | 85.3% (0.802) | ≥ 70% (NFR2) |
| HOG + SVM accuracy (macro-F1) | 61.1% (0.561) | CNN above baseline |
| McNemar exact test, CNN vs HOG + SVM | p < 0.001 | p < 0.05 |
| Synthetic contaminated items flagged / clean items wrongly rejected | 76.9% / 1.9% | Reported |
| Items sent to review / accuracy on the rest | 5.0% / 87.8% | Reported |
| Time per image on CPU incl. Grad-CAM (median / 95th percentile) | 41 ms / 43 ms | ≤ 1 second (NFR1) |

![Confusion matrices](outputs/confusion.png)
![Grad-CAM examples](outputs/gradcam.png)

The notebook is saved with all of its outputs, so you can read the results on GitHub without running anything.

## How to run it

You need Python 3.10 or newer and Git. No GPU is needed; the whole notebook runs in about 3 minutes on an ordinary laptop CPU.

1. Get the code:
   ```bash
   git clone https://github.com/ahmadal-faateh/CognitiveComputing-proofofconcept.git
   cd CognitiveComputing-proofofconcept
   ```
2. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Download the data and pretrained weights into `data/`. This fetches the TrashNet images (Yang & Thung, 2016) and the MobileNetV3-Large ImageNet weights (from the `d-li14/mobilenetv3.pytorch` repository):
   ```bash
   bash setup_data.sh
   ```
   On Windows, run this in Git Bash, or follow the steps inside `setup_data.sh` by hand.
4. Run the notebook:
   ```bash
   jupyter notebook SortWise_PoC.ipynb
   ```
   Then choose **Run All**. To run it without opening a browser:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace SortWise_PoC.ipynb
   ```

The results are written to `outputs/`: `results.json`, `confusion.png` and `gradcam.png`.

### Running in Google Colab

In a Colab cell, run `!git clone https://github.com/ahmadal-faateh/CognitiveComputing-proofofconcept.git` and `%cd CognitiveComputing-proofofconcept`, then run `!pip install -r requirements.txt` and `!bash setup_data.sh` before running the notebook cells.

## Files

| File | What it is |
|---|---|
| `SortWise_PoC.ipynb` | The proof of concept, with outputs |
| `m3net.py` | MobileNetV3-Large model definition |
| `safeload.py` | Loads the pretrained weights (an older PyTorch file format) without running any code from the file |
| `setup_data.sh` | Downloads the dataset and weights |
| `requirements.txt` | Python packages |
| `outputs/` | Saved results and figures |

## Limits

- The design uses the Kaggle Garbage Classification dataset (Mohamed, 2021). It could not be downloaded in the environment where this was built, so the proof of concept uses TrashNet. Its classes map onto five of the six SortWise classes (paper and cardboard → Paper; plastic; metal; glass; trash → Other).
- TrashNet has no battery class, so rule R1 (battery alert) is not tested here.
- Contamination is tested only on synthetic stains. The team's real soiled photos (test set T3) are used in Phase 3.
- The backbone is not fine-tuned yet (Phase 2 of Table 3.3), and no augmentation is used.

Phase 3 repeats this on the full Kaggle dataset with fine-tuning and the real test sets.

## References

- Howard, A., et al. (2019). Searching for MobileNetV3. *ICCV*, 1314–1324.
- Mohamed, M. (2021). *Garbage classification (12 classes)* [Data set]. Kaggle.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 618–626.
- Yang, M., & Thung, G. (2016). *Classification of trash for recyclability status* [CS229 project report]. Stanford University.
