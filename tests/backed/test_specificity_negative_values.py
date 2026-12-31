"""Specificity of matrices with negative values: one rule for every kind of input.

The scores are those of ``S - min(S)``, computed from the shifted values throughout. Dense input: every value is
shifted. Sparse input: every stored value is shifted, implicit zeros stay 0. The reference below is that definition.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an

N_OBS, N_VARS, K = 180, 70, 4
KEYS = ("archetypes", "upper_significance", "lower_significance")


def _counts() -> sp.csr_matrix:
    rng = np.random.default_rng(3)
    return sp.random(N_OBS, N_VARS, density=0.3, format="csr", random_state=3,
                     data_rvs=lambda size: rng.gamma(2.0, 1.0, size))


def _with_data(change) -> sp.csr_matrix:
    matrix = _counts()
    matrix.data = change(matrix.data)
    return matrix


def _stored_zeros(data):
    data = data - 2.0
    data[::7] = 0.0  # stored values like the others: they are shifted
    return data


def _empty_gene_and_cell() -> sp.csr_matrix:
    dense = _with_data(lambda d: d - 2.0).toarray()
    dense[:, 5] = 0.0
    dense[11, :] = 0.0
    return sp.csr_matrix(dense)


SPARSE = {
    "negative": _with_data(lambda d: d - 2.0),
    "all_negative": _with_data(lambda d: -d),
    "stored_zeros": _with_data(_stored_zeros),
    "empty_gene_and_cell": _empty_gene_and_cell(),
    "positive": _counts(),
}
DENSE = {name: matrix.toarray() for name, matrix in SPARSE.items()}
DENSE["z_scores"] = (DENSE["positive"] - DENSE["positive"].mean(0)) / DENSE["positive"].std(0)
DENSE["above_zero"] = DENSE["positive"] + 0.5  # a positive minimum is shifted to 0 as well

H = np.random.default_rng(4).dirichlet(np.ones(K), N_OBS)
LABELS = np.arange(N_OBS) % K


def _shifted(matrix):
    if sp.issparse(matrix):
        matrix = matrix.tocsr(copy=True)
        matrix.data = matrix.data - min(matrix.data.min(), 0.0)
        return matrix.toarray()
    return matrix - matrix.min()


def _reference(matrix, membership) -> dict:
    """Bernstein tail bounds, written out for a matrix of values >= 0."""
    V = _shifted(matrix)
    H_norm = membership / membership.mean(axis=0)
    observed = V.T @ H_norm
    counts = (V > 0).sum(axis=0)
    factor = np.divide(V.sum(axis=0), counts, out=np.zeros(N_VARS), where=counts > 0)
    row_p, col_p = counts / N_OBS, (V > 0).mean(axis=1)
    gamma = H_norm * (col_p / col_p.mean())[:, None]
    difference = observed - np.outer(row_p * factor, gamma.sum(axis=0))
    variance = np.outer(row_p * factor**2, (gamma**2).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        upper = difference**2 / (2 * (variance + difference * np.outer(factor, gamma.max(axis=0)) / 3))
        lower = difference**2 / (2 * variance)
    return {
        "archetypes": observed / N_OBS,
        "upper_significance": np.where(difference > 0, np.nan_to_num(upper), 0.0) / np.log(10),
        "lower_significance": np.where(difference < 0, np.nan_to_num(lower), 0.0) / np.log(10),
    }


@pytest.fixture
def scores(tmp_path):
    """``scores(matrix, backed=...)``: the raw result for the membership ``H``."""
    opened = []

    def compute(matrix, *, backed, n_threads=1, chunk_size=8192, labels=False):
        adata = ad.AnnData(matrix.copy())
        if backed:
            path = tmp_path / f"m{len(opened)}.h5ad"
            adata.write_h5ad(path)
            adata = ad.read_h5ad(path, backed="r")
            opened.append(adata)
        options = dict(n_threads=n_threads, backed_chunk_size=chunk_size, return_raw=True)
        if labels:
            return an.compute_feature_specificity(adata, LABELS, **options)
        return an.compute_archetype_feature_specificity(adata, H, **options)

    yield compute
    for adata in opened:
        adata.file.close()


def _assert_reference(got, want):
    for key in KEYS:
        scale = np.abs(want[key]).max()
        np.testing.assert_allclose(got[key], want[key], rtol=1e-9, atol=1e-11 * scale, err_msg=key)


@pytest.mark.parametrize("backed", [False, True], ids=["memory", "backed"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("name", SPARSE)
def test_sparse_input_follows_the_definition(scores, name, fmt, backed):
    _assert_reference(scores(SPARSE[name].asformat(fmt), backed=backed), _reference(SPARSE[name], H))


@pytest.mark.parametrize("backed", [False, True], ids=["memory", "backed"])
@pytest.mark.parametrize("name", DENSE)
def test_dense_input_follows_the_definition(scores, name, backed):
    _assert_reference(scores(DENSE[name], backed=backed), _reference(DENSE[name], H))


@pytest.mark.parametrize("name", SPARSE)
def test_sparse_results_have_the_same_bits_everywhere(scores, name):
    """In memory or backed, CSR or CSC, any blocks, any number of threads."""
    want = scores(SPARSE[name], backed=False)
    for fmt in ("csr", "csc"):
        for backed, n_threads, chunk_size in ((False, 8, 8192), (True, 1, 8192), (True, 8, 8192), (True, 8, 7)):
            got = scores(SPARSE[name].asformat(fmt), backed=backed, n_threads=n_threads, chunk_size=chunk_size)
            for key in KEYS:
                np.testing.assert_array_equal(got[key], want[key], err_msg=f"{key} {fmt} {backed} {n_threads} {chunk_size}")


@pytest.mark.parametrize("backed", [False, True], ids=["memory", "backed"])
@pytest.mark.parametrize("dense", [False, True], ids=["sparse", "dense"])
def test_labels_are_a_one_hot_membership(scores, dense, backed):
    matrix = DENSE["negative"] if dense else SPARSE["negative"]
    got = scores(matrix, backed=backed, labels=True)
    want = _reference(matrix, np.eye(K)[LABELS])
    _assert_reference({"archetypes": got["average_profile"], **{key: got[key] for key in KEYS[1:]}}, want)
