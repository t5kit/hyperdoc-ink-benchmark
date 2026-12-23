# hyperdoc-ink-benchmark

Unofficial, open Python re-implementation and benchmark of

> Ana Belén López-Baldomero, Marco Buzzelli, Francisco Moronta-Montero,
> Miguel Ángel Martínez-Domingo, Eva M. Valero.
> *Ink classification in historical documents using hyperspectral imaging and machine
> learning methods.* Spectrochimica Acta Part A 335, 125916, 2025.
> doi:10.1016/j.saa.2025.125916.

This project is not affiliated with the authors. As far as we know, no official code for
the classifiers has been published; if it is, prefer it.

**Status: work in progress.** Nothing here is validated yet.

## Goal

- Per-pixel classification of historical inks into three classes (pure metallo-gallate,
  carbon-containing, non-carbon-containing) from VNIR + SWIR reflectance spectra
  (400–1700 nm).
- The classical models of the paper (SVM, KNN, LDA, random forest, PLS-DA) with
  scikit-learn, plus an open 1D-CNN baseline in PyTorch, and median-filter cleaning of
  the predicted maps.
- An open, reproducible benchmark on the public **HYPERDOC** dataset
  ([Figshare 10.6084/m9.figshare.28319165](https://doi.org/10.6084/m9.figshare.28319165),
  CC BY 4.0): a loader, **document-level train/test splits published as files**, and
  per-pixel maps.

## Install

```
uv sync
uv run pytest -q
```

The dataset is not included in this repository. Download it from Figshare into `data/`.

## Citation

If you use this code, please cite the original paper and the dataset:

```bibtex
@article{lopezbaldomero2025ink,
  title   = {Ink classification in historical documents using hyperspectral imaging and
             machine learning methods},
  author  = {L{\'o}pez-Baldomero, Ana Bel{\'e}n and Buzzelli, Marco and
             Moronta-Montero, Francisco and Mart{\'i}nez-Domingo, Miguel {\'A}ngel and
             Valero, Eva M.},
  journal = {Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy},
  volume  = {335},
  pages   = {125916},
  year    = {2025},
  doi     = {10.1016/j.saa.2025.125916}
}
```

For the dataset, cite the HYPERDOC data descriptor (Scientific Data, 2025) and the
Figshare record above.

## License

Code: MIT. The HYPERDOC dataset is CC BY 4.0 by its authors. The paper is CC BY-NC-ND;
this repository does not copy its text or figures.
