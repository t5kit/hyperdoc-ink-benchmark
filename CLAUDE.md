# hyperdoc-ink-benchmark

**Unofficial** implementation of "Ink classification in historical documents using hyperspectral imaging and machine learning methods" (Ana Belén López-Baldomero, Marco Buzzelli, Francisco Moronta-Montero, Miguel Ángel Martínez-Domingo, Eva M. Valero / Spectrochimica Acta A 335, 2025, doi:10.1016/j.saa.2025.125916).
Not affiliated with the authors.

This file is part of the public GitHub repository. Do not add anything here (or in any
committed file) that should not be public:
- personal information: names, email addresses, local paths, machine details beyond what
  the README already states
- secrets: API keys, tokens, passwords
- private plans or correspondence (e.g. emails with the paper's authors)
- raw evaluation outputs and downloaded datasets (`results/`, `data/` are git-ignored)
- third-party content that cannot be redistributed

Put private notes in `notes/`, which is git-ignored. At the start of a session, read the
files in `notes/` if the directory exists.

## 1. Paper summary
- Task: classify each pixel of a hyperspectral image of a historical document into one
  of three ink classes: pure metallo-gallate (MGP), carbon-containing (CC),
  non-carbon-containing (NCC)
- Data: HYPERDOC "minicubes" (small cut-out cubes with per-pixel labels). Mock-ups of
  historical inks on parchment and on cotton, linen, hemp and cotton-linen papers, plus
  historical documents (Provincial Historical Archive, Royal Chancellery: illuminated
  manuscripts and genealogies)
- Input: VNIR (400–1000 nm, 121 bands) and SWIR (900–1700 nm, 161 bands), registered and
  fused, 5 nm steps
- Split at document level, about 75/25 (a later paper by the same group reports 109
  train / 36 test samples). The exact list is not published
- Models: SVM, KNN, LDA, random forest, PLS-DA, and one deep-learning model. A median
  filter "cleans" the predicted maps. Class balancing did not help
- Results: micro-accuracy above 90% for all models; the deep model best (about 98% macro
  F1), then SVM. On the historical case-study documents, SVM did better than the deep
  model

## 2. Decisions
- Python: h5py for the cubes, scikit-learn for the classical models, PyTorch for the CNN
- HYPERDOC layout (from the Figshare record): `minicubes.zip` (11.7 GB, 720 HDF5 files,
  `NNNNN-VNIR-<subset>.h5` and `NNNNN-SWIR-<subset>.h5`, float64), `GT.zip` (labels),
  `HYPERDOC_dataset_info.ods`, `Materials_label_and_colormap_assignation.ods`. Each file
  in the zip is compressed separately, so single files can be fetched by HTTP range
  request
- Start small: all historical documents (about 0.73 GB, VNIR + SWIR) plus a chosen subset
  of mock-ups; total about 2–4 GB
- Gaps in the paper (our choices, to revisit if the authors answer):
  - The deep model's architecture is not described. Use our own small 1D CNN on the
    fused spectrum and call it "our baseline", not a reproduction
  - The split is not published. Build document-level splits ourselves, publish them as
    files, and report several seeds
  - Hyperparameters other than the SVM's (RBF kernel, box constraint 10) are not given.
    Tune by cross-validation on the training documents only
  - Fusion of VNIR and SWIR in the overlap (900–1000 nm): keep VNIR below 950 nm and SWIR
    above (to check against the dataset paper)
  - RBF-SVM on millions of pixels: subsample per document and class, or use an
    approximate kernel; state which
- Metrics: micro accuracy, macro F1, per-class F1, confusion matrices; per-document
  results for the historical documents
- License: MIT. Do not copy text or figures of the paper (CC BY-NC-ND). Attribute the
  dataset (CC BY 4.0)

## 3. Working rules
- Ask before committing
- Everything must run for free: CPU/MPS locally; CUDA only on free GPU services
- Ask before downloading more than a few GB; list the files and sizes first
- Never commit data or derived cubes; splits are committed as lists of file IDs only

## 4. Design
```
src/hyperdoc_ink_benchmark/
├── data.py       # list / fetch HYPERDOC files, read minicubes and labels, fuse VNIR + SWIR
├── splits.py     # document-level splits, saved as JSON
├── classical.py  # SVM, KNN, LDA, RF, PLS-DA (scikit-learn pipelines)
├── cnn.py        # 1D CNN baseline (PyTorch)
├── clean.py      # median-filter cleaning of predicted maps
├── evaluate.py   # metrics, confusion matrices, per-document tables
└── cli.py        # train / evaluate / map commands
```

## 5. Plan
| Step | Work | How to check |
|---|---|---|
| 1 | List the Figshare files; fetch the metadata sheets and a few minicubes | Shapes, bands, labels printed; a few spectra plotted |
| 2 | Loader and VNIR + SWIR fusion | Fused spectrum continuous in the overlap |
| 3 | Document-level splits | No document in both train and test |
| 4 | Classical models | Accuracy table (expect above 90% micro, as in the paper) |
| 5 | 1D CNN baseline | Macro F1 next to the classical models |
| 6 | Median-filter cleaning and maps of the historical documents | Maps look plausible; per-document table |
| 7 | README with figures, banner and results | ― |

## 6. Commands
```
uv sync
uv run pytest -q
uv run ruff check .
```
