# STYRS · Solar cell inspection

[Open the web demo](https://styrs-solar-inspector.vercel.app/) · [Validation runs](https://github.com/22f3001505/STYRS/actions/workflows/evaluate.yml) · [Evaluation script](scripts/evaluate_tflite.py) · [Android client](SolarCellDetector)

STYRS is an experimental tool for reviewing solar cell images one at a time or in batches. The Streamlit app runs a TensorFlow Lite classifier and exports inspection reports. The most important question for this project is how often a defective cell gets through.

## Two images, the same prediction

| [Labeled good](solar_data/test/Good/elpv_2099.jpg) | [Labeled defective](solar_data/test/Defective/elpv_2102.jpg) |
| --- | --- |
| ![Validation cell 2099](solar_data/test/Good/elpv_2099.jpg) | ![Validation cell 2102](solar_data/test/Defective/elpv_2102.jpg) |
| Predicted good · score 0.771 | Predicted good · score 0.673 |

The second image is a missed defect. A high score alone cannot establish that a cell is safe to use.

## Validation results

I ran the bundled [model](solar_cell_model.tflite) over the 535 JPEGs in [the validation split](solar_data/test). The evaluation follows the [Streamlit preprocessing](app.py) with 300 × 300 RGB input, pixel values divided by 255 and a minimum top score of 0.60.

| Directory label | Predicted defective | Predicted good | Uncertain |
| --- | ---: | ---: | ---: |
| Defective | 9 | 234 | 6 |
| Good | 34 | 209 | 43 |

**Defect recall was 3.6%** when uncertain cases count as misses (9 of 249). The model also flagged 34 of 286 good cells. The [training script](train_model.py) uses this directory for validation, so these results cannot establish performance on unseen data. Keep this build out of production inspection.

The binary model produces two scores. The app marks a result uncertain when both fall below the threshold. The detailed defect labels such as "Crack" and "Dust" come from a hash of image bytes. Treat them as interface placeholders. They have no diagnostic meaning.

## Reproduce the evaluation

Use Python 3.12 from the repository root. This check runs independently of Flask and Streamlit.

```sh
git clone https://github.com/22f3001505/STYRS.git
cd STYRS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ai-edge-litert==2.5.0 numpy==2.6.0 pillow==13.0.0
python scripts/evaluate_tflite.py > results.csv
```

Each CSV row contains the file name, directory label, prediction and top score. The summary goes to the terminal. The [workflow](.github/workflows/evaluate.yml) reports the same counts. A successful run means the model executed on the dataset. It sets no minimum accuracy.

## Run the components

- **Streamlit** uses `solar_cell_model.tflite` directly. In a separate Python 3.12 environment, run `python -m pip install -r requirements.txt "tensorflow==2.19.*"` followed by `python -m streamlit run app.py`. Open [localhost on port 8501](http://localhost:8501) and select either image above.
- **Training** uses the Xception backbone in [train_model.py](train_model.py). Run `python train_model.py --data_dir ./solar_data` from the repository root to train a separate Keras model. The provenance of the bundled Lite export is unverified.
- **Flask** requires a compatible `best_model.keras` in the repository root. The repository omits that file. Run `python api_server.py` for local development. Check `model_loaded` at `GET /health` on port 5001 before sending a multipart `image` field to `POST /predict`.
- **Android** builds from [SolarCellDetector](SolarCellDetector). Open it in Android Studio or run `./gradlew assembleDebug` inside that folder with the Android SDK installed.

The [historical architecture notes](ARCHITECTURE.md) describe earlier experiments and packaging. The results above apply only to the current Lite file and preprocessing.

## License

This project is proprietary. All rights reserved.
