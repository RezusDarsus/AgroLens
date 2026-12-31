# Reproduction guide

Run all commands from the repository root. The study uses three environments to separate TensorFlow conversion, LiteRT measurements and GPU feature extraction. Existing results live under `experiments/results`. Scripts write new outputs under the ignored `experiments/runs` directory, except for explicit publishing or promotion. Keep the original model exports in `ml/output/nut_quality` unchanged.

## Quick, data-free replication

With Python 3.11 in a fresh environment, install the analysis dependencies. No GPU, model download or image archive is needed.

```sh
python -m pip install -r ml/requirements-analysis.txt
python -m pytest -q
python ml/publish_results.py --verify
python ml/study.py --folder experiments/results/benchmark --models nut_quality_model_float32
python ml/report.py
```

The verification command checks the entire published file inventory and recomputes the fixed ten-view results. The study command recalculates the temperature, selects the rule from validation scores and regenerates the subset and paired bootstrap analysis from saved per-image scores. The report command uses the published results, not scratch outputs. Continuous integration uses the same analysis path.

## Exact data and model inputs

The original measurement machine ran Windows with Python 3.14.7, LiteRT 2.2.0 and Pillow 13.0.0. In a separate 3.14 environment install `ml/requirements-runtime.txt`. Use this environment for dataset preparation, TFLite measurement, analysis and stress tests. The small analysis environment above is also sufficient for dataset preparation.

```sh
python ml/fetch_dataset.py
```

Alternatively download [Güneş V2](https://data.mendeley.com/datasets/dvvx6kst3f/2) manually, extract the outer archive and use `python ml/prepare_nut_quality.py --archive /path/to/nuts.zip`. To re-audit the extracted files use `python ml/prepare_nut_quality.py`. The source zip SHA-256, class counts, label order, filenames and exact split are checked. Do not add raw photos to Git.

## Reconstruct and export

Use a separate Python 3.11 environment with `python -m pip install -r ml/requirements.txt` for TensorFlow. The recover script recognizes the **specific archived Float32 MobileNetV2 graph**. It reads folded convolution weights, reconstructs residuals and the head and checks all three sample scores. It cannot recover optimizer state or the original batch normalization variables.

```sh
python ml/recover_inference.py
python ml/export_nut_quality_tflite.py
```

This exports Float32, dynamic range and INT8 variants from the folded model. The new INT8 representative set uses training data only, with 100 distinct objects per class. The original script's first 160 inputs represented 16 intact nuts. This is a re-export with a reconstructed graph, so do not attribute all differences to calibration sampling.

## Run the complete comparison

Switch back to the LiteRT environment. The original variants and the fresh INT8 candidate are evaluated on every validation and test view. Memory and timings depend on system load. The saved host timings include other workloads and should not determine deployment by themselves.

```sh
python ml/benchmark.py
python ml/benchmark.py --models experiments/runs/export/balanced_int8.tflite
python ml/study.py --models nut_quality_model_float32 nut_quality_model_dynamic_range nut_quality_model_int8 balanced_int8
python ml/explain.py
python ml/stress.py
```

Use the TensorFlow environment for the two checks below. The first compares Keras and every saved prediction tensor with identical input pixels. The second holds model weights fixed and swaps JPEG decoders.

```sh
python ml/validate_nut_quality_tflite.py
python ml/sensitivity.py
```

## Architecture comparison

Use a separate environment with `ml/requirements-probes.txt` and a PyTorch wheel matching the available accelerator. The measured runs used PyTorch 2.14.0+cu130 and torchvision 0.29.0+cu130. The command also supports CPU. ImageNet weights download on first use.

```sh
python ml/linear_probe.py
```

All three frozen backbones receive the same 224-pixel RGB views, ImageNet normalization and global pooling. Only a linear classification layer is retrained. Each head uses AdamW, batch 128, learning rate 0.003, 12 epochs and validation cross-entropy selection. Seeds 7, 42 and 2026 vary the head initialization and shuffle. Do not interpret this as nine independent end-to-end CNN fine-tuning runs. Embeddings are computed in inference mode without fitting preprocessing to the test set.

Optional full training from ImageNet in the TensorFlow environment uses `python ml/train_nut_quality.py --seed 42` followed by `python ml/evaluate_nut_quality.py`. A fresh seed directory is required to avoid overwriting a run. This route is independent of the archived model experiment. Exact reproduction of the unseeded historical checkpoint is not promised.

## Update a release intentionally

After running the full pipeline, `python ml/publish_results.py` refreshes the public snapshot and its checksum inventory. `python ml/report.py` regenerates the PDF and budget graph. Review all editorial claims against any changed measurements. `python ml/promote.py` copies the exact Float32 model and paired policy to Flutter, including numerical test fixtures. The bundled Android path requires Float32 input and output. Do not copy an INT8 file into its place. Run both test suites and update the research text before sharing changed weights.

## Field data

See [the prospective protocol](../docs/field/PROTOCOL.md). The older plant-health scripts, including `train.py` and `export_tflite.py`, are separate archival work. Do not use them to generate nut-quality weights.
