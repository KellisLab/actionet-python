"""Truncated SVD utilities and algorithm selection.

Provides :func:`run_svd` (public) plus the private algorithm-selection and
compression handling helpers used by both :func:`run_svd` and the kernel
routines in :mod:`.kernel`.
"""

import contextlib
import logging
import os
import shutil
import warnings
from typing import Any, Iterator, Optional, Union

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from ..io.compression import (
    format_compression_summary,
    get_storage_metadata_from_adata,
    is_compressed_storage,
)
from ..io.chunking import (
    DEFAULT_BACKED_READ_CHUNK_SIZE,
    resolve_backed_write_chunk_size,
)
from ..io.lazy_transform import (
    LazyTransform,
    _lazy_params_for_metadata,
    _resolve_lazy_backed_transform,
    _validate_lazy_transform,
)
from ..io._resident import format_bytes, normalize_resident, resolve_resident_budget
from ..io.backed_adapter import BackedAnnDataAdapter
from ..io.matrix_source import MatrixSource
from ..io.object_writer import write_plain_matrix
from ..io.operator import open_backed_operator_for, reject_backed_view
from ..io.rewrite import scratch_file

_logger = logging.getLogger("actionet")

_SVD_ALGORITHM_TO_ID = {
    "lanczos": 0,
    "halko": 1,
}
_SVD_ID_TO_ALGORITHM = {v: k for k, v in _SVD_ALGORITHM_TO_ID.items()}
_SVD_BACKEND_CPU = "cpu"


def _svd_diagnostics(result: dict) -> dict:
    """The solver diagnostics of a ``_core`` SVD or kernel-reduction result, as Python scalars."""
    return {
        "svd_converged": bool(result["svd_converged"]),
        "svd_n_restarts": int(result["svd_n_restarts"]),
        "svd_n_matvec": int(result["svd_n_matvec"]),
    }


def _lazy_solver_params(lazy_transform: Optional[LazyTransform]) -> dict:
    """Lazy-transform provenance of a solve, for ``uns``; only log transforms are recorded."""
    logged = lazy_transform is not None and lazy_transform._apply_log1p
    return _lazy_params_for_metadata(lazy_transform if logged else None)


def _warn_if_not_converged(diagnostics: dict, *, context: str) -> None:
    if diagnostics["svd_converged"]:
        return
    n_restarts = diagnostics["svd_n_restarts"]
    warnings.warn(
        f"{context}: Lanczos did not converge in {n_restarts} restarts; the result is the "
        "approximation from the last cycle. Increase `max_iter`.",
        RuntimeWarning,
        stacklevel=3,
    )


def _normalize_algorithm(algorithm: Optional[str], *, context: str) -> str:
    if algorithm is None:
        return "auto"
    if not isinstance(algorithm, str):
        raise TypeError(f"`{context}` must be a string algorithm name")
    name = algorithm.strip().lower()
    allowed = {"auto", *list(_SVD_ALGORITHM_TO_ID)}
    if name not in allowed:
        raise ValueError(f"Invalid algorithm `{algorithm}`. Allowed: {sorted(allowed)}")
    return name


def _select_svd_algorithm_inmemory(S: Any, algorithm: str, verbose: bool = True) -> int:
    """Auto-select an SVD algorithm for an in-memory matrix.

    Defaults:

    - Sparse inputs -> Lanczos. It is as fast as Halko at its defaults, or
      faster, and accurate, while Halko's worst singular value is 1-5% off.
      See ``docs/svd_algorithm_benchmark.md``.
    - Dense inputs -> Halko.

    Sparse ``nnz`` is 64-bit clean because ``libactionet`` force-defines
    ``ARMA_64BIT_WORD``, so Lanczos handles matrices with more than 2^31
    non-zero entries directly. The remaining hard limit is per-axis: matrix
    row and column counts must fit in ``INT_MAX`` (~2.1B). Inputs that exceed
    that limit will fail inside the C++ SVD entry points with a clear error.
    """
    if algorithm != "auto":
        return _SVD_ALGORITHM_TO_ID[algorithm]

    if sp.issparse(S):
        total_elements = S.nnz
        sparsity = 1.0 - (total_elements / np.prod(S.shape))
        if verbose:
            _logger.info("Auto-selected Lanczos for sparse matrix (%.1f%% sparse)", 100 * sparsity)
        return _SVD_ALGORITHM_TO_ID["lanczos"]

    total_elements = np.prod(S.shape)
    if verbose:
        _logger.info("Auto-selected Halko for dense matrix (%d elements)", total_elements)
    return _SVD_ALGORITHM_TO_ID["halko"]


def _select_svd_algorithm_backed(algorithm: str, verbose: bool = True) -> int:
    """Auto-select an SVD algorithm for a backed (HDF5-streamed) matrix.

    For backed inputs, Halko is the unconditional auto-default because its
    fixed number of passes gives a predictable NNZ-proportional I/O cost
    model: ``iters+1`` for the solve over a CSR file with at least as many
    cells as genes (the fused pass; see ``fuse_normal`` of
    :func:`~actionet.io.operator.open_backed_operator_for`), and
    ``2*(iters+1)`` over a CSR file with fewer cells than genes, a CSC file
    or a dense matrix. A kernel reduction adds one pass, a correction the
    pass of its design product; over a dense matrix both add one more for
    their other setup product. That is easier to reason about for
    atlas-scale streaming than Lanczos's convergence-driven iteration count.
    See ``context/DECISIONS.md`` ("Backed SVD algorithm default") and
    ``docs/svd_algorithm_benchmark.md``. Lanczos remains available as an
    explicit backed choice via ``algorithm="lanczos"``.
    """
    if algorithm == "auto":
        if verbose:
            _logger.info("Detected backed AnnData: selecting Halko")
        return _SVD_ALGORITHM_TO_ID["halko"]

    return _SVD_ALGORITHM_TO_ID[algorithm]


def _select_svd_algorithm(
    source: Optional[MatrixSource],
    S: Union[np.ndarray, sp.spmatrix],
    algorithm: str,
    verbose: bool = True,
) -> int:
    """Algorithm for the in-memory matrix ``S``, which is that of ``source`` if given.

    The layers of a backed AnnData are in memory, but ``"auto"`` selects
    Halko for them as for ``.X``: the default belongs to the storage mode of
    the object, and both agree to rounding with a solve over the file.
    """
    if source is not None and source.is_backed:
        return _select_svd_algorithm_backed(algorithm, verbose)
    return _select_svd_algorithm_inmemory(S, algorithm, verbose)


def _chunk_target_bytes(backed_target_chunk_mb: Optional[float]) -> int:
    if backed_target_chunk_mb is None:
        return 0
    target = float(backed_target_chunk_mb)
    if target <= 0:
        raise ValueError("`backed_target_chunk_mb` must be > 0 when provided")
    return int(target * 1024 * 1024)


def _resident_budget_bytes(backed_resident_budget_mb: Optional[float]) -> Optional[int]:
    if backed_resident_budget_mb is None:
        return None
    budget = float(backed_resident_budget_mb)
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("`backed_resident_budget_mb` must be > 0 when provided")
    return int(budget * 1024 * 1024)


def _check_backed_resident(backed_resident: Any, backed_resident_budget_mb: Optional[float]) -> None:
    """Raise ``ValueError`` for invalid ``backed_resident`` options; in-memory inputs ignore valid ones."""
    normalize_resident(backed_resident, name="backed_resident")
    _resident_budget_bytes(backed_resident_budget_mb)


def _resident_message(context: str, op: Any, mode: Any, budget: int) -> str:
    """One line on whether a solve keeps the backed matrix in memory."""
    decoded = getattr(op, "resident_decoded_bytes", None)
    if decoded is None:
        return (
            f"{context}: dense backed matrix, read from the file on every pass "
            "(`backed_resident` applies to sparse matrices only)"
        )
    size = format_bytes(int(decoded))
    if bool(getattr(op, "resident_capable", False)):
        return f"{context}: keeping the backed matrix in memory after the first pass ({size})"
    if mode is False:
        return f"{context}: reading the backed matrix from the file on every pass (backed_resident=False)"
    return (
        f"{context}: reading the backed matrix from the file on every pass: in memory it takes "
        f"{size}, above the resident budget of {format_bytes(budget)} (see `backed_resident`)"
    )


def _maybe_decompress_backed_path(
    adata: AnnData,
    *,
    layer: Optional[str],
    allow_compressed: bool,
    write_chunk_size: int,
    verbose: bool,
    context: str,
) -> Optional[str]:
    if allow_compressed:
        return None

    metadata = get_storage_metadata_from_adata(adata, layer=layer)
    if not is_compressed_storage(metadata):
        return None

    temp_path = scratch_file(adata.filename, prefix="actionet_oom_")
    try:
        free_bytes = shutil.disk_usage(os.path.dirname(temp_path)).free
        required_bytes = int(1.05 * _decoded_bytes(adata, layer)) + (1 << 20)
        if free_bytes < required_bytes:
            warnings.warn(
                (
                    f"{context}: insufficient disk for auto-decompression in {os.path.dirname(temp_path)} "
                    f"(need ~{required_bytes / 1e9:.1f} GB free, have {free_bytes / 1e9:.1f} GB). "
                    f"Continuing with compressed matrix ({format_compression_summary(metadata)}). "
                    "The environment variable ACTIONET_SCRATCH_DIR chooses another directory."
                ),
                UserWarning,
                stacklevel=5,  # the caller of the function that enters _open_solver_operator
            )
            os.remove(temp_path)
            return None
        write_plain_matrix(adata, layer, temp_path, chunk_size=write_chunk_size)
        if verbose:
            print(f"[{context}] decompressed the matrix to {temp_path}")
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    return temp_path


def _decoded_bytes(adata: AnnData, layer: Optional[str]) -> int:
    """Bytes of a backed matrix without compression."""
    node = BackedAnnDataAdapter(adata).file_handle["X" if layer is None else f"layers/{layer}"]
    datasets = [node[name] for name in node] if hasattr(node, "keys") else [node]
    return sum(int(dataset.size) * dataset.dtype.itemsize for dataset in datasets)


@contextlib.contextmanager
def _open_solver_operator(
    adata: AnnData,
    source: MatrixSource,
    *,
    context: str,
    lazy_transform: Optional[LazyTransform],
    chunk_size: int,
    write_chunk_size: int,
    allow_compressed: bool,
    target_chunk_mb: Optional[float] = None,
    n_threads: int = 0,
    verbose: bool = False,
    resident: Any = "auto",
    resident_budget_mb: Optional[float] = None,
    fuse_normal: Optional[bool] = None,
    prefetch: Optional[bool] = None,
) -> Iterator[Any]:
    """Operator over the backed matrix of ``source``, set up for a solve.

    A solve makes many passes over the matrix, so

    - compressed storage is first decompressed to a temporary file (unless
      ``allow_compressed``), which is removed on exit;
    - a sparse matrix is kept in memory after the first pass when it fits the
      resident budget (``resident``, ``resident_budget_mb``; see
      ``backed_resident`` of :func:`run_svd`). This also holds for the
      temporary copy. Results do not depend on it. With ``verbose`` one
      message says which of the two happens.

    ``fuse_normal`` is the option of :func:`open_backed_operator_for`: whether
    Halko runs its fused variant (one pass per power iteration instead of
    two) on a CSR file with at least as many cells as genes. ``None`` leaves
    the default of the core, which is on. Unlike the resident mode it changes
    results, in their last digits; ``False`` gives the bits of the unfused
    solve. ``prefetch`` is the option of the same name there (``None``: the
    default of the core, on); it changes no result.
    """
    reject_backed_view(adata, context=context)
    resident_mode = normalize_resident(resident, name="backed_resident")
    resident_explicit_bytes = _resident_budget_bytes(resident_budget_mb)
    row_scale_factors, apply_log1p, log_scale = _resolve_lazy_backed_transform(
        source,
        lazy_transform=lazy_transform,
    )
    io_target_chunk_bytes = _chunk_target_bytes(target_chunk_mb)

    temp_path: Optional[str] = None
    try:
        temp_path = _maybe_decompress_backed_path(
            adata,
            layer=source.layer,
            allow_compressed=allow_compressed,
            write_chunk_size=write_chunk_size,
            verbose=verbose,
            context=context,
        )
        # After the decompression: the default budget follows the memory available now.
        resident_budget = resolve_resident_budget(resident_mode, resident_explicit_bytes)
        with open_backed_operator_for(
            adata,
            layer=source.layer,
            context=context,
            chunk_size=chunk_size,
            row_scale_factors=row_scale_factors,
            apply_log1p=apply_log1p,
            log_scale=log_scale,
            file_path=temp_path if temp_path is not None else str(adata.filename),
            io_target_chunk_bytes=io_target_chunk_bytes,
            n_threads=n_threads,
            # The budget is resolved: "auto" takes it as given.
            resident="auto" if resident_budget > 0 else False,
            resident_budget_bytes=resident_budget if resident_budget > 0 else None,
            fuse_normal=fuse_normal,
            prefetch=prefetch,
        ) as op:
            if verbose:
                _logger.info(_resident_message(context, op, resident_mode, resident_budget))
            yield op
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.remove(temp_path)


def run_svd(
    X: Union[AnnData, np.ndarray, sp.spmatrix],
    n_components: int = 30,
    algorithm: Optional[str] = "auto",
    max_iter: int = 0,
    seed: int = 0,
    verbose: bool = True,
    return_operator_compatible: bool = True,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
    layer: Optional[str] = None,
    allow_compressed: bool = False,
    backed_target_chunk_mb: Optional[float] = None,
    backed_n_threads: int = 0,
    lazy_transform: Optional[LazyTransform] = None,
    backed_write_chunk_size: Optional[int] = None,
    backed_resident: Union[bool, str] = "auto",
    backed_resident_budget_mb: Optional[float] = None,
) -> dict:
    """Compute truncated SVD decomposition.

    Parameters
    ----------
    X : AnnData, np.ndarray, or scipy.sparse matrix
        Input data. Backed (HDF5-streamed) inputs must be a backed AnnData;
        raw h5py-backed matrix handles are not supported.
    n_components : int
        Number of singular values/vectors to compute (at least 1).
    algorithm : str or None
        SVD algorithm: ``"auto"``, ``"lanczos"``, or ``"halko"``.
        ``"auto"`` selects based on matrix properties and storage mode.
        Sparse inputs with ``nnz > 2^31 - 1`` are supported directly by
        Lanczos; per-axis row/column counts must still fit in ``INT_MAX``.
    max_iter : int
        Maximum iterations for iterative solvers (0 = solver default).
    seed : int
        Random seed.
    verbose : bool
        Print progress messages.
    return_operator_compatible : bool
        If True, return only ``{"u", "d", "v"}`` suitable for
        :func:`.kernel.reduce_kernel_from_svd`.
    backed_chunk_size : int
        Row/element chunk size for backed **read/compute** streaming
        (default ``8192``).
    layer : str or None
        Layer to use when ``X`` is an AnnData (None uses ``.X``). AnnData
        holds the layers of a backed object in memory; the solve uses that
        copy, which may differ from the file, and the ``backed_*`` options
        then have no effect.
    allow_compressed : bool
        Allow compressed backed storage without decompression.
    backed_target_chunk_mb : float or None
        Target chunk size in MiB for backed I/O (None = auto).
    backed_n_threads : int
        Thread count for backed operator compute loops (0 = auto).
        Only used for backed (operator) execution paths.
    lazy_transform : LazyTransform or None
        Pre-computed lazy transform for backed AnnData inputs.
    backed_write_chunk_size : int or None
        Row/element chunk size for write-heavy backed preparation, currently
        automatic decompression. ``None`` (default) uses the shared write
        default of ``16384``. Atlas-scale HDF5 rewrites may benefit from
        starting with ``32768``; larger values use proportionally more
        temporary memory.
    backed_resident : bool or "auto"
        Whether a backed **sparse** matrix is kept in memory after the first
        pass of the solve, so that the remaining passes (5 of Halko's 6 over
        a CSR file with at least as many cells as genes, 11 of its 12
        otherwise, about 27 of Lanczos's 28) read nothing. Results are bitwise
        the same either way; only time and memory change.

        - ``"auto"`` (default): kept if the decoded matrix fits the budget.
          Decoded, a matrix takes 12 bytes per stored value (float64 values,
          int32 indices): 0.8 GB for 65 million values, 6.2 GB for 519
          million. The default budget is a quarter of the memory limit of the
          process (the physical memory, or the limit of its cgroup: a SLURM
          job or a container) and at most half of the memory that is
          available when the solve starts.
        - ``False``: never kept. Memory use stays at a few hundred MB, and
          every pass reads the file.
        - ``True``: always kept, whatever its size.

        The memory is freed when the solve ends. Dense backed matrices are
        always read from the file; the option has no effect on them.
        In-memory inputs, and layers of a backed AnnData, ignore it.
    backed_resident_budget_mb : float or None
        Budget in MiB for ``backed_resident="auto"``, replacing the default
        budget. It is taken as given, without regard to the memory of the
        machine. Ignored for ``True`` and ``False``.

    Returns
    -------
    dict
        SVD result with keys ``"u"`` (left singular vectors, cells x k),
        ``"d"`` (singular values), ``"v"`` (right singular vectors,
        features x k).

        When ``return_operator_compatible=False``, the result additionally
        carries provenance metadata and solver diagnostics alongside ``"u"``,
        ``"d"``, ``"v"``:

        - ``svd_algorithm``: integer id of the SVD algorithm actually used
          (``0`` = Lanczos, ``1`` = Halko).
        - ``svd_algorithm_name``: human-readable name for the resolved id.
        - ``svd_backend_requested`` / ``svd_backend_resolved``: SVD backend
          slot for future GPU dispatch. Both are currently ``"cpu"``.
        - ``svd_converged``: False when Lanczos reached ``max_iter`` before
          converging (always True for Halko).
        - ``svd_n_restarts``: Lanczos restarts (0 for Halko).
        - ``svd_n_matvec``: products with the matrix or its transpose,
          counted per vector.

    Warns
    -----
    RuntimeWarning
        If Lanczos does not converge within ``max_iter`` iterations. The
        result is then the approximation from the last iteration.
    """
    backed_chunk_size, backed_write_chunk_size = resolve_backed_write_chunk_size(
        backed_chunk_size,
        backed_write_chunk_size,
    )

    if backed_n_threads < 0:
        raise ValueError("`backed_n_threads` must be >= 0")
    _check_backed_resident(backed_resident, backed_resident_budget_mb)

    algorithm_name = _normalize_algorithm(algorithm, context="algorithm")

    is_backed_anndata = isinstance(X, AnnData) and bool(getattr(X, "isbacked", False))
    source_ctx: Optional[MatrixSource] = (
        MatrixSource(X, layer=layer) if isinstance(X, AnnData) else None
    )

    if lazy_transform is not None:
        if not is_backed_anndata:
            raise ValueError(
                "`lazy_transform` in `run_svd` requires a backed AnnData input "
                "so row-sum scaling factors can be streamed from the source matrix."
            )
        _validate_lazy_transform(lazy_transform, layer=layer, source=source_ctx)

    if source_ctx is not None and source_ctx.reads_file:
        algorithm_id = _select_svd_algorithm_backed(algorithm_name, verbose)
        with _open_solver_operator(
            X,
            source_ctx,
            context="run_svd",
            lazy_transform=lazy_transform,
            chunk_size=backed_chunk_size,
            write_chunk_size=backed_write_chunk_size,
            allow_compressed=allow_compressed,
            target_chunk_mb=backed_target_chunk_mb,
            n_threads=backed_n_threads,
            verbose=verbose,
            resident=backed_resident,
            resident_budget_mb=backed_resident_budget_mb,
        ) as op:
            result = _core.run_svd(op, n_components, max_iter, seed, algorithm_id, verbose)
    else:
        # Imported here: the package ``tools`` imports this module.
        from ..tools.anndata import anndata_to_matrix

        matrix = anndata_to_matrix(X, layer=layer) if source_ctx is not None else X
        algorithm_id = _select_svd_algorithm(source_ctx, matrix, algorithm_name, verbose)
        result = _core.run_svd(matrix, n_components, max_iter, seed, algorithm_id, verbose)

    diagnostics = _svd_diagnostics(result)
    _warn_if_not_converged(diagnostics, context="run_svd")

    if return_operator_compatible:
        result = {"u": result["u"], "d": result["d"], "v": result["v"]}
    else:
        result = dict(result)
        result.update(diagnostics)
        result.update(
            {
                "svd_algorithm": algorithm_id,
                "svd_algorithm_name": _SVD_ID_TO_ALGORITHM.get(
                    algorithm_id, f"unknown({algorithm_id})"
                ),
                "svd_backend_requested": _SVD_BACKEND_CPU,
                "svd_backend_resolved": _SVD_BACKEND_CPU,
            }
        )

    return result
