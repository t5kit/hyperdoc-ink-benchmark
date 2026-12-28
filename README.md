![A historical document next to its predicted ink classes](docs/banner.png)

# hyperdoc-ink-benchmark

Which ink was a historical document written with? This project answers that pixel by pixel
from hyperspectral images (400–1700 nm), on the public **HYPERDOC** dataset. It sorts ink
into three classes:

- **pure metallo-gallate** (iron-gall type ink)
- **carbon-containing** (carbon ink, alone or in a mixture)
- **non-carbon-containing** (sepia, or metallo-gallate mixed with sepia or earth)

It is an unofficial, open Python re-implementation and benchmark of

> Ana Belén López-Baldomero, Marco Buzzelli, Francisco Moronta-Montero,
> Miguel Ángel Martínez-Domingo, Eva M. Valero.
> *Ink classification in historical documents using hyperspectral imaging and machine
> learning methods.* Spectrochimica Acta Part A 335, 125916, 2025.
> doi:10.1016/j.saa.2025.125916.

This project is not affiliated with the authors. As far as we know, no official code for
the classifiers has been published; if it is, prefer it. All results below are ours, not
the authors'.

## Results

Test scores in %, mean ± standard deviation over five document-level splits. "Cleaned"
means after filtering the predicted maps. The CNN was trained five times on each split, from
different random starting weights, and counts with its mean per split.

**All test documents** (mock-ups and historical)

| Model | Accuracy | Accuracy, cleaned | Macro F1 | Macro F1, cleaned |
|---|---|---|---|---|
| SVM | 86.6 ± 5.0 | 88.8 ± 5.5 | 86.1 ± 5.4 | 88.3 ± 5.9 |
| CNN | 85.6 ± 5.1 | 87.7 ± 5.5 | 84.9 ± 5.6 | 87.1 ± 6.0 |
| Random forest | 84.0 ± 4.0 | 85.4 ± 4.5 | 83.4 ± 4.4 | 84.8 ± 4.9 |
| KNN | 83.3 ± 4.4 | 85.8 ± 4.7 | 82.8 ± 4.7 | 85.3 ± 4.9 |
| LDA | 79.8 ± 4.4 | 81.3 ± 5.1 | 78.5 ± 5.7 | 80.0 ± 6.3 |
| PLS-DA | 79.6 ± 6.1 | 81.2 ± 7.2 | 77.8 ± 8.0 | 79.4 ± 9.0 |

**Historical test documents only**

| Model | Accuracy | Accuracy, cleaned | Macro F1 | Macro F1, cleaned |
|---|---|---|---|---|
| SVM | 94.5 ± 5.1 | 95.2 ± 5.8 | 88.0 ± 7.8 | 89.6 ± 9.1 |
| CNN | 95.2 ± 4.6 | 95.8 ± 4.8 | 89.7 ± 6.4 | 91.0 ± 7.1 |
| Random forest | 93.4 ± 4.7 | 94.3 ± 5.4 | 86.3 ± 7.4 | 87.9 ± 8.6 |
| KNN | 91.5 ± 5.2 | 93.6 ± 5.4 | 82.3 ± 7.6 | 86.0 ± 8.6 |
| LDA | 84.3 ± 7.0 | 83.9 ± 7.3 | 71.1 ± 6.5 | 70.5 ± 7.2 |
| PLS-DA | 85.7 ± 6.7 | 85.4 ± 7.2 | 74.5 ± 7.8 | 74.0 ± 8.1 |

- **The SVM is slightly ahead overall, the CNN on the historical documents.** Both gaps are
  small. The CNN averages about 1 point less than the SVM overall, and is ahead on the
  historical documents in four of five splits. Between trainings on the same split, its
  overall accuracy varies by about 2 points (standard deviation).
- **We do not reach the paper's scores.** The paper reports more than 90% accuracy for every
  model and about 98% macro F1 for its deep model. Our splits, our training sample and
  possibly our class grouping differ. We tested the first two on the SVM (next section):
  neither explains the gap reliably.
- **The choice of test documents matters a lot.** The accuracy of the SVM ranges from 78% to
  92% between splits.
- **Most errors confuse pure metallo-gallate ink with the non-carbon class**, which includes
  metallo-gallate mixtures.

### Why are the scores lower than the paper's?

We retrained the SVM with one thing changed at a time. Accuracy on all test documents in %,
before cleaning, mean ± standard deviation over the five splits:

| Training set | Pixels | Accuracy |
|---|---|---|
| **As in the tables above** | 50,000 | 86.6 ± 5.0 |
| Same test pixels, but other minicubes of the test documents are in training | 50,000 | 88.6 ± 2.4 |
| Random split by minicube, ignoring documents (other test pixels) | 50,000 | 89.3 ± 1.6 |
| Fewer pixels | 12,500 | 84.8 ± 5.4 |
| Fewer pixels | 25,000 | 86.1 ± 5.0 |
| More pixels | 100,000 | 87.2 ± 4.5 |
| All mock-ups of the training documents, not only our selection | 50,000 | 86.8 ± 4.8 |
| All mock-ups of the training documents, not only our selection | 100,000 | 87.2 ± 4.5 |

- **Seeing the test documents in training adds about 2 points**, but most of that comes from
  one split (+7.2 points; the other four range from −0.7 to +2.2).
- **More training pixels add little.** Going from 50,000 to 100,000 adds 0.6 points overall
  and nothing on the historical documents.
- **More mock-ups do not help on average.** Single splits move by up to 3 points, in both
  directions.
- **One ink causes 31% of the errors.** Metallo-gallate mixed with earth is about 8% of the
  test pixels, and half of it is taken for pure metallo-gallate. Without these pixels in the
  test, the same SVM scores 90.0 ± 3.4. This is a hint, not a better result: we do not know
  whether the paper treats this ink as we do.
- **The rest is open.** We have not retrained with another class grouping or another CNN
  design, and we do not know how the paper split its samples.

### A document that works, and one that does not

Predictions for *Genealogies_06*, which holds two inks. No part of this document was used
to train the models shown. All maps, and the CNN scores of single documents below, come from
the first of the five trainings.

![Maps of Genealogies_06: most ink pixels are classified correctly](docs/map_good.png)

In the first crop of *Genealogies_11*, most of the handwriting is wrongly labeled as carbon
ink. Cleaning cannot repair this: where most pixels are wrong, it removes the right ones.

![Maps of Genealogies_11: the text of the first crop is misclassified](docs/map_hard.png)

## Read this before using the numbers

- **Ink type and document type go together in the historical part.** All 22 *Royal* documents
  are on parchment and hold only pure metallo-gallate ink, and are almost always classified
  correctly. A model may partly recognize the document rather than the ink, so the
  historical accuracy looks better than the task is. Carbon ink is the weak point: in
  *Province_03*, only 33% (SVM) and 50% (CNN) of it is recognized.
- **The models name the ink; they do not find it.** Ink positions come from the ground truth,
  in training, in the scores and in the maps.
- **The three classes are our reading of the dataset's labels.** Ink mixed with an unknown
  substance is left out.

## Method, and where it differs from the paper

| Step | What we do | Known from the paper? |
|---|---|---|
| Data | All 96 historical minicubes and 76 of the 264 mock-ups ([list](splits/mockups.json)) | We use fewer mock-ups |
| Sensors | VNIR below 950 nm, SWIR from 950 nm on, no correction: 261 bands | Not described; our choice |
| Splits | 54 documents, 41 for training and 13 for testing, five random splits ([lists](splits/)) | Theirs is not published |
| Training pixels | About 50,000 per split, with one cap per document and class | Our choice |
| SVM | RBF kernel, C = 10 | Yes |
| KNN, LDA, random forest, PLS-DA | Tuned by cross-validation over training documents | Settings not given |
| CNN | Four convolution layers, our own design; **not a reproduction** of the paper's model | Architecture not described |
| Cleaning | Each class filtered on its own in a 5 × 5 window | The paper uses a median filter |

The two sensors do not agree exactly where they meet: in the historical minicubes, the mean
of an ink steps by up to about 14%.
Leaving out 900–1000 nm changes the accuracy of the SVM only from 86.6% to 86.3%, so this
step does not drive the results.

## Run it

You need [uv](https://docs.astral.sh/uv/) and about 10 GB of disk space. Everything runs
without an NVIDIA GPU.

```
uv sync
uv run pytest -q
```

Fetch the data (4.3 GB). Only the needed files are taken out of the 11.7 GB archive on
Figshare; run the commands again if the connection drops, and they continue where they
stopped.

```
alias hyperdoc="uv run python -m hyperdoc_ink_benchmark.cli"
hyperdoc fetch $(seq 265 360)
hyperdoc fetch $(uv run python -c "import json; print(*json.load(open('splits/mockups.json')))")
```

Train on the five splits, then score:

```
for seed in 0 1 2 3 4; do
  hyperdoc train --seed $seed
  hyperdoc train-cnn --seed $seed
  hyperdoc repeat-cnn --seed $seed
done
hyperdoc evaluate
hyperdoc map
uv run python docs/make_figures.py
```

`repeat-cnn` trains the CNN four more times. The last command prints the tables above and
redraws the images in `docs/`. Tables, trained models and maps are written to `results/`. To look at single minicubes, use
`hyperdoc inspect 296` or `hyperdoc fuse 296`; `hyperdoc --help` lists all commands.
`hyperdoc check-svm` reruns the checks against the paper's scores, for example
`hyperdoc check-svm --seed 0 --split shared` or `--seed 0 --pixels 100000`. The CNN
scores can differ slightly from ours, because GPU training is not fully repeatable.

`check-svm --mockups all` needs the other mock-ups with ink as well (6.5 GB more to
download, 14 GB on disk):

```
hyperdoc fetch $(uv run python -c "import json; s = json.load(open('splits/seed0.json')); print(*s['train'], *s['test'])")
```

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

The document images in `docs/` are drawn from HYPERDOC (López-Baldomero et al., CC BY 4.0,
[10.6084/m9.figshare.28319165](https://doi.org/10.6084/m9.figshare.28319165)); we show
three of their bands as a color view and add our ink maps.
