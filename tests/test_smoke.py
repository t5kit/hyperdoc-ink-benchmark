import hyperdoc_ink_benchmark


def test_version():
    assert hyperdoc_ink_benchmark.__version__ == "0.1.0"


def test_hdf5_and_svm_on_toy_spectra(tmp_path):
    # Toy check of the stack: spectra in HDF5 (float64, as in HYPERDOC) and an RBF SVM.
    import h5py
    import numpy as np
    from sklearn.svm import SVC

    rng = np.random.default_rng(0)
    bands = np.linspace(400, 1700, 282)
    centers = [600.0, 900.0, 1300.0]
    x = np.concatenate(
        [np.exp(-((bands - c) / 150.0) ** 2) + 0.05 * rng.standard_normal((40, 282))
         for c in centers]
    )
    y = np.repeat(np.arange(3), 40)
    path = tmp_path / "toy.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("cube", data=x)
    with h5py.File(path, "r") as f:
        x = f["cube"][:]
    assert x.dtype == np.float64
    clf = SVC(kernel="rbf", C=10).fit(x[::2], y[::2])
    assert clf.score(x[1::2], y[1::2]) > 0.95
