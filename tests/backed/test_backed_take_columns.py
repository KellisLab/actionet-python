"""Tests for the C++ backed_take_columns binding."""

import numpy as np
import pytest
import scipy.sparse as sp

from .conftest import make_test_adata, open_backed


@pytest.fixture(params=["csr", "csc"])
def backed_sparse(request, tmp_path):
    """Yield (backed_adata, in_memory_X) tuples for CSR and CSC."""
    fmt = request.param
    adata = make_test_adata(n_cells=96, n_genes=72, sparse_fmt=fmt)
    X_mem = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    backed = open_backed(tmp_path, adata)
    return backed, X_mem, fmt


@pytest.fixture
def backed_dense(tmp_path):
    """Yield (backed_adata, in_memory_X) for a dense-backed file."""
    adata = make_test_adata(n_cells=50, n_genes=30, sparse_fmt="dense")
    X_mem = np.asarray(adata.X)
    backed = open_backed(tmp_path, adata)
    return backed, X_mem


def _create_op(adata, group_path="/X"):
    from actionet import _core
    return _core.create_backed_operator(
        file_path=str(adata.filename),
        group_path=group_path,
    )


class TestBackedTakeColumnsSparse:
    """Tests for sparse-backed takeColumns via backed_take_columns."""

    def test_dense_output_all_rows(self, backed_sparse):
        from actionet import _core
        backed, X_mem, fmt = backed_sparse
        op = _create_op(backed)
        cols = np.array([0, 5, 10, 2], dtype=np.int64)
        result = _core.backed_take_columns(op, cols, prefer_sparse=False)
        expected = X_mem[:, cols]
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_sparse_output_all_rows(self, backed_sparse):
        from actionet import _core
        backed, X_mem, fmt = backed_sparse
        op = _create_op(backed)
        cols = np.array([1, 3, 7], dtype=np.int64)
        result = _core.backed_take_columns(op, cols, prefer_sparse=True)
        assert sp.issparse(result)
        expected = X_mem[:, cols]
        np.testing.assert_allclose(result.toarray(), expected, atol=1e-12)

    def test_row_indices(self, backed_sparse):
        from actionet import _core
        backed, X_mem, fmt = backed_sparse
        op = _create_op(backed)
        cols = np.array([0, 5, 10], dtype=np.int64)
        rows = np.array([2, 10, 50, 90], dtype=np.int64)
        result = _core.backed_take_columns(op, cols, row_indices=rows, prefer_sparse=False)
        expected = X_mem[np.ix_(rows, cols)]
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_duplicate_row_indices_preserved(self, backed_sparse):
        from actionet import _core
        backed, X_mem, fmt = backed_sparse
        op = _create_op(backed)
        cols = np.array([0, 5, 10], dtype=np.int64)
        rows = np.array([10, 2, 10, 90, 2], dtype=np.int64)
        result = _core.backed_take_columns(
            op, cols, row_indices=rows, prefer_sparse=False
        )
        expected = X_mem[np.ix_(rows, cols)]
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_duplicate_row_indices_preserved_sparse(self, backed_sparse):
        """Sparse output must scatter a repeated source row to every slot.

        Regression for the takeColumnsSparse row_map bug that recorded only
        the first output slot per source row, silently dropping duplicates.
        """
        from actionet import _core
        backed, X_mem, fmt = backed_sparse
        op = _create_op(backed)
        cols = np.array([0, 5, 10], dtype=np.int64)
        rows = np.array([10, 2, 10, 90, 2], dtype=np.int64)
        result = _core.backed_take_columns(
            op, cols, row_indices=rows, prefer_sparse=True
        )
        assert sp.issparse(result)
        expected = X_mem[np.ix_(rows, cols)]
        np.testing.assert_allclose(result.toarray(), expected, atol=1e-12)

    def test_duplicate_rows_and_columns_sparse(self, backed_sparse):
        """Sparse output preserves duplicates on both axes simultaneously."""
        from actionet import _core
        backed, X_mem, fmt = backed_sparse
        op = _create_op(backed)
        cols = np.array([5, 5, 0, 5], dtype=np.int64)
        rows = np.array([3, 3, 20, 3], dtype=np.int64)
        result = _core.backed_take_columns(
            op, cols, row_indices=rows, prefer_sparse=True
        )
        assert sp.issparse(result)
        expected = X_mem[np.ix_(rows, cols)]
        np.testing.assert_allclose(result.toarray(), expected, atol=1e-12)

    def test_empty_columns(self, backed_sparse):
        from actionet import _core
        backed, X_mem, fmt = backed_sparse
        op = _create_op(backed)
        cols = np.array([], dtype=np.int64)
        result = _core.backed_take_columns(op, cols, prefer_sparse=False)
        assert result.shape == (96, 0)

    def test_duplicate_columns_preserved(self, backed_sparse):
        from actionet import _core
        backed, X_mem, fmt = backed_sparse
        op = _create_op(backed)
        cols = np.array([3, 3, 5, 3], dtype=np.int64)
        result = _core.backed_take_columns(op, cols, prefer_sparse=False)
        expected = X_mem[:, cols]
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_single_column(self, backed_sparse):
        from actionet import _core
        backed, X_mem, fmt = backed_sparse
        op = _create_op(backed)
        cols = np.array([42], dtype=np.int64)
        result = _core.backed_take_columns(op, cols, prefer_sparse=False)
        expected = X_mem[:, cols]
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_out_of_range_indices_rejected(self, backed_sparse):
        from actionet import _core
        backed, _, _ = backed_sparse
        op = _create_op(backed)
        with pytest.raises(IndexError, match="column index out of range"):
            _core.backed_take_columns(
                op, np.array([72], dtype=np.int64), prefer_sparse=False
            )
        with pytest.raises(IndexError, match="row index out of range"):
            _core.backed_take_columns(
                op,
                np.array([0], dtype=np.int64),
                row_indices=np.array([96], dtype=np.int64),
                prefer_sparse=False,
            )


class TestBackedTakeColumnsDense:
    """Tests for dense-backed takeColumns."""

    def test_dense_output_all_rows(self, backed_dense):
        from actionet import _core
        backed, X_mem = backed_dense
        op = _create_op(backed)
        cols = np.array([0, 5, 10, 2], dtype=np.int64)
        result = _core.backed_take_columns(op, cols, prefer_sparse=False)
        expected = X_mem[:, cols]
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_sparse_output(self, backed_dense):
        from actionet import _core
        backed, X_mem = backed_dense
        op = _create_op(backed)
        cols = np.array([1, 3, 7], dtype=np.int64)
        result = _core.backed_take_columns(op, cols, prefer_sparse=True)
        assert sp.issparse(result)
        expected = X_mem[:, cols]
        np.testing.assert_allclose(result.toarray(), expected, atol=1e-12)

    def test_row_indices(self, backed_dense):
        from actionet import _core
        backed, X_mem = backed_dense
        op = _create_op(backed)
        cols = np.array([0, 5, 10], dtype=np.int64)
        rows = np.array([2, 10, 30], dtype=np.int64)
        result = _core.backed_take_columns(op, cols, row_indices=rows, prefer_sparse=False)
        expected = X_mem[np.ix_(rows, cols)]
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_out_of_range_indices_rejected(self, backed_dense):
        from actionet import _core
        backed, _ = backed_dense
        op = _create_op(backed)
        with pytest.raises(IndexError, match="column index out of range"):
            _core.backed_take_columns(
                op, np.array([30], dtype=np.int64), prefer_sparse=False
            )
        with pytest.raises(IndexError, match="row index out of range"):
            _core.backed_take_columns(
                op,
                np.array([0], dtype=np.int64),
                row_indices=np.array([50], dtype=np.int64),
                prefer_sparse=False,
            )


# ---------------------------------------------------------------------------
# Scan, read and scatter of a CSR take (core-cleanup P8, slice F)
# ---------------------------------------------------------------------------

N_OBS, N_VAR = 5000, 120
RARE, EMPTY = 7, 11  # a column with three entries, and one without any
SCATTERED = 13  # a column with 30 entries, in 13% to 26% of the read units of either layout
ALL_IN_ONE = {"chunk_size": 10**6, "io_target_chunk_bytes": 1 << 30}
INDEX_BYTES, VALUE_BYTES = 4, 8


def _count_matrix():
    rng = np.random.default_rng(3)
    X = sp.random(N_OBS, N_VAR, density=0.2, random_state=rng, format="lil", dtype=np.float64)
    X[:, RARE] = 0.0
    X[:, EMPTY] = 0.0
    X[[40, 2500, 4990], RARE] = [[2.0], [3.0], [4.0]]
    X[:, SCATTERED] = 0.0
    X[np.arange(20, N_OBS, 166)[:30], SCATTERED] = 5.0
    X = sp.csr_matrix(X)
    X.eliminate_zeros()
    X.sort_indices()
    return X


def _write(path, X, *, chunks=None, index_dtype="int32", value_dtype="float64"):
    import h5py

    with h5py.File(path, "w") as f:
        g = f.create_group("X")
        g.attrs["encoding-type"] = f"{X.format}_matrix"
        g.attrs["encoding-version"] = "0.1.0"
        g.attrs["shape"] = np.asarray(X.shape, dtype=np.int64)
        g.create_dataset("data", data=X.data.astype(value_dtype), chunks=chunks)
        g.create_dataset("indices", data=X.indices.astype(index_dtype), chunks=chunks)
        g.create_dataset("indptr", data=X.indptr.astype("int64"))
    return str(path)


@pytest.fixture(scope="module")
def csr_files(tmp_path_factory):
    """One matrix as CSR with contiguous and with chunked storage, and as CSC."""
    root = tmp_path_factory.mktemp("takes")
    X = _count_matrix()
    return X, {
        "csr": _write(root / "contiguous.h5ad", X),
        "csr_chunked": _write(root / "chunked.h5ad", X, chunks=(1000,)),
        "csc": _write(root / "csc.h5ad", sp.csc_matrix(X)),
    }


def _open(path, **kwargs):
    from actionet import _core
    return _core.create_backed_operator(file_path=path, group_path="/X", **kwargs)


def _take(op, cols, rows=None, sparse=False):
    from actionet import _core
    return _core.backed_take_columns(
        op, np.asarray(cols, dtype=np.int64),
        row_indices=None if rows is None else np.asarray(rows, dtype=np.int64), prefer_sparse=sparse)


def _read_by(op, *args, **kwargs):
    """The result of a take, and the reads it made."""
    from actionet import _core
    _core.backed_block_profile(op, reset=True)
    out = _take(op, *args, **kwargs)
    return out, _core.backed_block_profile(op)


def _assert_csc_equal(got, expected):
    """Same arrays, not only same values: sorted rows, no explicit zeros, no duplicates."""
    expected = sp.csc_matrix(expected)
    expected.sort_indices()
    expected.eliminate_zeros()
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got.indptr, expected.indptr)
    np.testing.assert_array_equal(got.indices, expected.indices)
    np.testing.assert_array_equal(got.data, expected.data)


_rng = np.random.default_rng(9)
COLUMNS = {
    "one": [5],
    "rare": [RARE],
    "scattered": [SCATTERED],
    "empty": [EMPTY],
    "none": [],
    "repeated": [5, 0, N_VAR - 1, 5, RARE, EMPTY, 5],
    "all": _rng.permutation(N_VAR),
}
ROWS = {
    "all": None,
    "one": [2500],
    "few": [40, 3, 40, 4999, 0, 40],  # read row by row
    "limit": _rng.choice(N_OBS, 4096),
    "many": _rng.choice(N_OBS, 6000),  # above 4,096: a scan of every block
}


@pytest.mark.parametrize("name", ["csr", "csr_chunked", "csc"])
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("blocking", [{"chunk_size": 64}, {"chunk_size": 1500}, ALL_IN_ONE])
def test_takes_match_memory(csr_files, name, rows, blocking):
    X, files = csr_files
    selected = X if ROWS[rows] is None else X[ROWS[rows]]
    for threads in (1, 3, 0):
        op = _open(files[name], n_threads=threads, **blocking)
        for cols in COLUMNS.values():
            expected = selected[:, cols]
            np.testing.assert_array_equal(_take(op, cols, ROWS[rows]), expected.toarray())
            _assert_csc_equal(_take(op, cols, ROWS[rows], sparse=True), expected)


@pytest.mark.parametrize("index_dtype", ["int32", "int64", "uint16", "int8"])
@pytest.mark.parametrize("value_dtype", ["float32", "float16", "int64", "uint8"])
def test_takes_of_every_width(tmp_path, csr_files, index_dtype, value_dtype):
    X, _ = csr_files
    X = X.astype(np.float64)
    X.data = np.ceil(X.data * 50.0)  # 1 to 200: exact in every type
    if value_dtype == "int64":
        X.data[::7] = 2.0**62  # above the integers that a double holds one by one
    path = _write(tmp_path / "widths.h5ad", X, index_dtype=index_dtype, value_dtype=value_dtype)
    op = _open(path, chunk_size=1500, n_threads=3)
    for cols in (COLUMNS["repeated"], [RARE], [SCATTERED]):
        for rows in (None, ROWS["few"], ROWS["many"]):
            expected = (X if rows is None else X[rows])[:, cols]
            np.testing.assert_array_equal(_take(op, cols, rows), expected.toarray())
            _assert_csc_equal(_take(op, cols, rows, sparse=True), expected)


def test_sparse_and_dense_takes_agree_under_a_transform(csr_files):
    X, files = csr_files
    kwargs = {"row_scale_factors": 0.5 + np.random.default_rng(4).random(N_OBS), "apply_log1p": True, "log_scale": 1.7}
    for name in ("csr", "csc"):
        for rows in ROWS.values():
            first = None
            for blocking in ({"chunk_size": 64}, ALL_IN_ONE):
                op = _open(files[name], n_threads=3, **blocking, **kwargs)
                dense = _take(op, COLUMNS["all"], rows)
                _assert_csc_equal(_take(op, COLUMNS["all"], rows, sparse=True), dense)
                first = dense if first is None else first
                np.testing.assert_array_equal(dense, first)


@pytest.mark.parametrize("name", ["csr", "csr_chunked"])
@pytest.mark.parametrize("sparse", [False, True])
def test_a_take_reads_only_what_it_needs(csr_files, name, sparse):
    X, files = csr_files
    # Nothing found: the indices alone. Three entries far apart: the indices and three values.
    for col, values in ((EMPTY, 0), (RARE, 3)):
        out, profile = _read_by(_open(files[name], **ALL_IN_ONE), [col], sparse=sparse)
        assert profile["n_blocks"] == profile["blocks_read"] == 1
        assert profile["bytes_read"] == INDEX_BYTES * X.nnz + VALUE_BYTES * values
        assert profile["value_reads"] == (1 if values else 0)
        assert out.sum() == X[:, [col]].sum()
    # 30 entries: by points where HDF5 reads whole chunks anyway, else all values.
    _, profile = _read_by(_open(files[name], **ALL_IN_ONE), [SCATTERED], sparse=sparse)
    assert profile["bytes_read"] == INDEX_BYTES * X.nnz + VALUE_BYTES * (30 if name == "csr_chunked" else X.nnz)
    # A common column is in every read unit: all values, in one read.
    _, profile = _read_by(_open(files[name], **ALL_IN_ONE), [5], sparse=sparse)
    assert profile["bytes_read"] == (INDEX_BYTES + VALUE_BYTES) * X.nnz
    # Few rows: those rows only, a repeated one once.
    rows = ROWS["few"]
    _, profile = _read_by(_open(files[name], **ALL_IN_ONE), COLUMNS["all"], rows, sparse=sparse)
    assert profile["nnz_read"] == sum(X[r].nnz for r in set(rows))


def test_takes_use_a_block_that_is_in_memory(csr_files):
    from actionet import _core
    X, files = csr_files
    for resident, blocking in ((0, ALL_IN_ONE), (2**64 - 1, {"chunk_size": 1500})):
        op = _open(files["csr"], resident_budget_bytes=resident, **blocking)
        _core.operator_product(op, np.ones((N_VAR, 1)), "forward")
        for rows in ROWS.values():
            expected = (X if rows is None else X[rows])[:, COLUMNS["repeated"]]
            for sparse in (False, True):
                out, profile = _read_by(op, COLUMNS["repeated"], rows, sparse=sparse)
                assert profile["blocks_read"] == profile["bytes_read"] == 0
                np.testing.assert_array_equal(out.toarray() if sparse else out, expected.toarray())
    # Not in memory yet: the sparse take of all rows fills a resident store, the dense one does not.
    for sparse in (False, True):
        op = _open(files["csr"], chunk_size=1500, resident_budget_bytes=2**64 - 1)
        out, profile = _read_by(op, COLUMNS["repeated"], sparse=sparse)
        assert profile["resident_value_blocks"] == (profile["n_blocks"] if sparse else 0)
        np.testing.assert_array_equal(out.toarray() if sparse else out, X[:, COLUMNS["repeated"]].toarray())


def test_sparse_take_drops_zeros_and_keeps_nan(tmp_path):
    X = sp.csr_matrix((3, 3), dtype=np.float64)
    X.indptr, X.indices = np.array([0, 2, 3, 5]), np.array([0, 1, 1, 0, 1])
    X.data = np.array([0.0, np.nan, 5.0, -0.0, 1.0])
    op = _open(_write(tmp_path / "zeros.h5ad", X))
    for rows, order in ((None, [0, 1, 2]), ([2, 0, 1], [2, 0, 1])):
        out = _take(op, [0, 1], rows, sparse=True)
        assert out.nnz == 3 and out.indptr.tolist() == [0, 0, 3] and out.indices.tolist() == [0, 1, 2]
        np.testing.assert_array_equal(out.data, np.array([np.nan, 5.0, 1.0])[order])


def test_takes_of_unsorted_and_duplicated_rows(tmp_path):
    """Duplicates are summed before the transform, for either output and every way to select rows."""
    X = _count_matrix()
    rng = np.random.default_rng(6)
    indices, data, indptr = [], [], [0]
    for r in range(N_OBS):
        i, v = X[r].indices, X[r].data
        if r % 50 == 0 and i.size:
            again = rng.choice(i.size, size=2)
            i, v = np.concatenate([i, i[again]]), np.concatenate([v, v[again]])
            order = rng.permutation(i.size)
            i, v = i[order], v[order]
        indices.append(i)
        data.append(v)
        indptr.append(indptr[-1] + i.size)
    messy = sp.csr_matrix(X.shape, dtype=np.float64)
    messy.indptr, messy.indices, messy.data = np.array(indptr), np.concatenate(indices), np.concatenate(data)
    path = _write(tmp_path / "messy.h5ad", messy)
    clean = messy.copy()
    clean.sum_duplicates()
    reference = np.log1p(clean.toarray())
    for blocking in ({"chunk_size": 64}, ALL_IN_ONE):
        op = _open(path, n_threads=3, apply_log1p=True, **blocking)
        for rows in ROWS.values():
            dense = _take(op, COLUMNS["repeated"], rows)
            expected = (reference if rows is None else reference[rows])[:, COLUMNS["repeated"]]
            np.testing.assert_allclose(dense, expected, rtol=1e-12)
            _assert_csc_equal(_take(op, COLUMNS["repeated"], rows, sparse=True), dense)
