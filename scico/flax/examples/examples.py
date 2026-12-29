# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Generation and loading of data used in Flax example scripts."""

import hashlib
import json
import os
import shutil
from typing import Any, Callable, Dict, List, NoReturn, Optional, Sequence, Tuple, Union

import numpy as np

from scico.flax.train.typed_dict import DataSetDict
from scico.numpy import Array
from scico.typing import Shape

from .data_generation import (
    generate_blur_data,
    generate_ct_data,
    generate_foam1_images,
    generate_foam2_images,
    generate_foam_data,
)
from .data_preprocessing import ConfigImageSetDict, build_image_dataset, get_bsds_data
from .typed_dict import CTDataSetDict

#: Fraction of the source images held back for testing by
#: :func:`load_image_data`.
IMAGE_DATA_TEST_SPLIT = 0.2
#: Seed for the random components of the preprocessing applied by
#: :func:`load_image_data`.
IMAGE_DATA_SEED = 1234
#: Number of partitions into which the generated data stream is divided.
NUM_DATA_PARTITIONS = 2
#: Index, within a generated data stream, of the training partition.
TRAIN_PARTITION = 0
#: Index, within a generated data stream, of the testing partition.
TEST_PARTITION = 1
#: Name of the scheme by which data is generated, cached and divided into training and
#: testing partitions, included in the cache key so that data cached under an earlier
#: scheme is not read. `indexed-pool` denotes a single undifferentiated pool of images,
#: each determined by its own index in the generated stream, from which the partitions are
#: selected on loading.
DATA_SCHEME = "indexed-pool"

#: A pool of generated data: an `index` entry giving the index in the generated stream of
#: each of its images, and one entry per data array, holding one image per index.
DataPool = Dict[str, Any]


def get_cache_path(cache_path: Optional[str] = None) -> Tuple[str, str]:
    """Get input/output SCICO cache path.

    Args:
        cache_path: Given cache path. If ``None`` SCICO default cache
            path is constructed.

    Returns:
        The cache path and a display string with private user path
        information stripped.
    """
    if cache_path is None:
        cache_path = os.path.join(os.path.expanduser("~"), ".cache", "scico", "examples", "data")
        subpath = str.split(cache_path, ".cache")
        cache_path_display = "~/.cache" + subpath[-1]
    else:
        cache_path_display = cache_path

    return cache_path, cache_path_display


def _canonicalize_cache_param(value: Any) -> Any:
    """Construct a canonical descriptor of a cache key parameter.

    Convert a parameter value into a canonical, JSON-serializable
    descriptor, suitable both for hashing by :func:`data_cache_key` and
    for inclusion in the parameter record written alongside cached data.

    Arrays are described by their shape, dtype and a digest of their
    values. Arrays of floating point type are cast to
    :attr:`~numpy.float32` before the digest is computed, so that the
    same kernel constructed at different floating point precisions is
    given the same descriptor. Callables are described by their
    qualified name, which does not distinguish between distinct
    instances of the same callable class.

    Args:
        value: Parameter value to describe.

    Returns:
        A canonical descriptor of `value`.
    """
    if value is None:
        return "none"
    if isinstance(value, bool):  # must precede the int branch since bool is an int
        return f"bool:{value}"
    if isinstance(value, (int, np.integer)):
        return f"int:{int(value)}"
    if isinstance(value, (float, np.floating)):
        return f"float:{float(value):.12g}"
    if isinstance(value, str):
        return f"str:{value}"
    if isinstance(value, (tuple, list)):
        return [_canonicalize_cache_param(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _canonicalize_cache_param(value[k]) for k in sorted(value)}
    if callable(value):  # must precede the array branch since operators have a shape
        name = getattr(value, "__qualname__", None) or type(value).__qualname__
        module = getattr(value, "__module__", None) or type(value).__module__
        return f"callable:{module}.{name}"
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        arr = np.asarray(value)
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        digest = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:12]
        return f"array:{tuple(arr.shape)}:{arr.dtype}:{digest}"
    return f"repr:{value!r}"


def data_cache_key(params: Dict[str, Any], length: int = 10) -> str:
    """Construct a cache key from data generation parameters.

    Construct a short string that identifies a set of data generation
    parameters, for use as a component of a cache path. Parameter sets
    that differ in any value are given distinct keys, with two
    exceptions: arrays of floating point type are compared after a cast
    to :attr:`~numpy.float32`, so that the same array constructed at
    different precisions yields the same key, and callables are
    compared by qualified name, which does not distinguish between
    distinct instances of the same callable class.

    The number of training and testing images should *not* be included
    in `params`. The data cache has superset semantics: a cached file
    holding more images than requested is used by taking a prefix of
    the data it contains, so that a smaller request can be satisfied
    from the data generated for a larger one.

    Args:
        params: Parameters determining the content of the generated
            data.
        length: Number of characters of the digest to return.

    Returns:
        A key identifying the parameter set.
    """
    canonical = json.dumps(
        {key: _canonicalize_cache_param(params[key]) for key in sorted(params)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:length]


def _imgfunc_cache_tag(imgfunc: Callable) -> str:
    """Derive a cache family tag from an image generation function.

    Strip a leading ``generate_`` and trailing ``_images`` from the
    qualified name of `imgfunc`, if present, so that the default image
    generators (:func:`.data_generation.generate_foam1_images` and
    :func:`.data_generation.generate_foam2_images`) yield the tags
    `foam1` and `foam2`, matching the cache family names used before
    this function was introduced. A non-default `imgfunc` yields a
    distinct tag, so that data generated with different image
    generation functions is not conflated under the same family name.

    Args:
        imgfunc: Image generation function.

    Returns:
        A tag identifying `imgfunc`, for use as part of a cache family
        name.
    """
    name = getattr(imgfunc, "__qualname__", None) or type(imgfunc).__qualname__
    if name.startswith("generate_"):
        name = name[len("generate_") :]
    if name.endswith("_images"):
        name = name[: -len("_images")]
    return name


def get_data_cache_dir(
    family: str, params: Dict[str, Any], cache_path: Optional[str] = None
) -> Tuple[str, str]:
    """Get the cache directory for a data family and parameter set.

    The returned directory is `cache_path`/`family`/`key`, where `key`
    is the :func:`data_cache_key` of `params`. Data generated with
    different parameters is therefore cached separately rather than
    overwriting or invalidating data generated with other parameters.

    Args:
        family: Name identifying the type of data, e.g. `ct_foam2`.
        params: Parameters determining the content of the generated
            data, as described in :func:`data_cache_key`.
        cache_path: Base cache path. If ``None`` the SCICO default
            cache path is used.

    Returns:
        The data cache directory and a display string with private user
        path information stripped.
    """
    cache_path, cache_path_display = get_cache_path(cache_path)
    key = data_cache_key(params)
    return (
        os.path.join(cache_path, family, key),
        os.path.join(cache_path_display, family, key),
    )


def write_data_cache_params(data_dir: str, params: Dict[str, Any]) -> None:
    """Write a record of the parameters of cached data.

    Write the parameters from which the cache key of `data_dir` was
    constructed to a `params.json` file within it, so that the content
    of an otherwise opaque cache directory can be identified.

    Args:
        data_dir: Data cache directory, as returned by
            :func:`get_data_cache_dir`.
        params: Parameters determining the content of the generated
            data.
    """
    record = {key: _canonicalize_cache_param(params[key]) for key in sorted(params)}
    with open(os.path.join(data_dir, "params.json"), "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)


def partition_indices(partition: int, nimg: int) -> List[int]:
    """Indices, within a generated data stream, of a partition's images.

    The partitions of a data stream are taken from disjoint residues
    modulo :data:`NUM_DATA_PARTITIONS`, so that the `n`-th image of a
    partition is determined by `n` alone: it depends neither on the
    number of images taken for that partition, nor on the number taken
    for any other.

    Args:
        partition: Index of the partition, e.g. :data:`TRAIN_PARTITION`.
        nimg: Number of images in the partition.

    Returns:
        The indices of the partition's images, in order.
    """
    return [NUM_DATA_PARTITIONS * n + partition for n in range(nimg)]


def read_data_pool(npz_file: str) -> Optional[DataPool]:
    """Read a cached pool of generated data.

    Args:
        npz_file: Path of the `.npz` file holding the pool.

    Returns:
        The contents of the pool, including the `index` array giving the
        index in the generated stream of each of its images, or ``None``
        if the file does not exist.
    """
    if not os.path.isfile(npz_file):
        return None
    npz = np.load(npz_file)
    return {key: npz[key] for key in npz.files}


def pool_missing_indices(pool: Optional[DataPool], indices: Sequence[int]) -> List[int]:
    """Determine which of the required images a pool does not hold.

    Args:
        pool: A pool as returned by :func:`read_data_pool`, or ``None``
            if there is no cached pool.
        indices: Indices of the required images.

    Returns:
        The required indices absent from the pool, in order, without
        repetition.
    """
    present = set() if pool is None else {int(k) for k in pool["index"]}
    missing: List[int] = []
    for k in indices:
        if k not in present:
            present.add(k)
            missing.append(k)
    return missing


def extend_data_pool(
    pool: Optional[DataPool], indices: Sequence[int], data: Dict[str, Array]
) -> DataPool:
    """Add generated images to a pool of data.

    Args:
        pool: A pool as returned by :func:`read_data_pool`, or ``None``
            if there is no cached pool.
        indices: Indices in the generated stream of the images in `data`.
        data: Generated images, one entry per image in each of its
            arrays.

    Returns:
        The pool extended with the generated images, its entries ordered
        by index.
    """
    extended: DataPool = {"index": np.asarray(indices, dtype=np.int64)}
    extended.update({key: np.asarray(value) for key, value in data.items()})
    if pool is not None:
        extended = {key: np.concatenate((pool[key], extended[key])) for key in extended}
    order = np.argsort(extended["index"], kind="stable")
    # Entries are ordered by index so that a pool is independent of the order in which it
    # was extended.
    return {key: value[order] for key, value in extended.items()}


def pool_positions(pool: DataPool, indices: Sequence[int]) -> np.ndarray:
    """Determine the positions within a pool of the images at given indices.

    Args:
        pool: A pool as returned by :func:`read_data_pool`.
        indices: Indices in the generated stream of the required images,
            all of which the pool must hold.

    Returns:
        An index array selecting the required images from each of the
        pool's arrays, in the order in which they were requested.
    """
    position = {int(k): n for n, k in enumerate(pool["index"])}
    return np.array([position[k] for k in indices], dtype=np.int64)


def list_data_cache(cache_path: Optional[str] = None) -> List[Tuple[str, str, int]]:
    """List the cached example script training data.

    Args:
        cache_path: Base cache path. If ``None`` the SCICO default
            cache path is used.

    Returns:
        A list of (`family`, `key`, `size`) tuples, one per cache entry,
        where `size` is the total size in bytes of the files in that
        entry.
    """
    cache_path, _ = get_cache_path(cache_path)
    entries: List[Tuple[str, str, int]] = []
    for data_dir, family, key in _find_data_cache_entries(cache_path):
        size = sum(os.path.getsize(os.path.join(data_dir, name)) for name in os.listdir(data_dir))
        entries.append((family, key, size))
    return sorted(entries)


def clear_data_cache(
    family: Optional[str] = None,
    key: Optional[str] = None,
    cache_path: Optional[str] = None,
) -> List[str]:
    """Delete cached example script training data.

    Delete the cache entries matching `family` and `key`, which are
    unrestricted when ``None``. Only directories recognized as data
    cache entries are deleted; the downloaded source image data, which
    is expensive to replace and independent of the data generation
    parameters, is never deleted.

    Args:
        family: Name identifying the type of data, e.g. `ct_foam2`, or
            ``None`` for all families.
        key: Cache key, as constructed by :func:`data_cache_key`, or
            ``None`` for all keys.
        cache_path: Base cache path. If ``None`` the SCICO default
            cache path is used.

    Returns:
        A list of the cache entry directories that were deleted.
    """
    cache_path, _ = get_cache_path(cache_path)
    deleted: List[str] = []
    for data_dir, entry_family, entry_key in _find_data_cache_entries(cache_path):
        if family is not None and entry_family != family:
            continue
        if key is not None and entry_key != key:
            continue
        shutil.rmtree(data_dir)
        deleted.append(data_dir)
        family_dir = os.path.dirname(data_dir)
        if not os.listdir(family_dir):
            os.rmdir(family_dir)
    return sorted(deleted)


def _find_data_cache_entries(cache_path: str) -> List[Tuple[str, str, str]]:
    """Find the data cache entries within a cache path.

    A data cache entry is a `cache_path`/`family`/`key` directory
    containing at least one of the data files written by the data
    loaders. Identifying entries by their content, rather than by a
    list of known family names, ensures that no other content of the
    cache path can be mistaken for an entry.

    Args:
        cache_path: Base cache path.

    Returns:
        A list of (`directory`, `family`, `key`) tuples, one per entry.
    """
    entries: List[Tuple[str, str, str]] = []
    if not os.path.isdir(cache_path):
        return entries
    for family in sorted(os.listdir(cache_path)):
        family_dir = os.path.join(cache_path, family)
        if not os.path.isdir(family_dir):
            continue
        for key in sorted(os.listdir(family_dir)):
            data_dir = os.path.join(family_dir, key)
            if not os.path.isdir(data_dir):
                continue
            if any(
                os.path.isfile(os.path.join(data_dir, name))
                for name in ("pool.npz", "train.npz", "test.npz")
            ):
                entries.append((data_dir, family, key))
    return entries


def print_legacy_cache_warning(
    cache_path: str, names: Sequence[str], cache_path_display: str
) -> None:  # pragma: no cover
    """Display a warning for superseded cache files, if any are present.

    Display a warning naming any of the cache files written by versions
    of SCICO that cached data in a single file per data family, rather
    than one per set of data generation parameters. Such files are never
    read or deleted by the data loaders, and may be deleted by hand.

    Args:
        cache_path: Base cache path.
        names: Names of the superseded cache files for the relevant
            data family.
        cache_path_display: Display form of the base cache path.
    """
    stale = [name for name in names if os.path.isfile(os.path.join(cache_path, name))]
    if stale:
        print(
            "NOTE: Data cached by an earlier version of SCICO is no longer read, and may be\n"
            f"      deleted from path {cache_path_display}: " + ", ".join(stale)
        )


def load_ct_data(
    train_nimg: int,
    test_nimg: int,
    size: int,
    nproj: int,
    imgfunc: Callable = generate_foam2_images,
    seed: int = 1234,
    cache_path: Optional[str] = None,
    verbose: bool = False,
) -> Tuple[CTDataSetDict, ...]:  # pragma: no cover
    """
    Load or generate CT data.

    Load or generate CT data for training of machine learning network
    models. If cached data generated with the same parameters exists,
    and enough data of the requested size is available, data is loaded
    and returned.

    Data is cached in a `ct_<tag>/<key>` subdirectory of `cache_path`,
    where `tag` is derived from `imgfunc` (`foam2` for the default
    image generator; see :func:`_imgfunc_cache_tag`) and `key` is the
    :func:`data_cache_key` of the parameters determining the content of
    the data: all of the parameters of this function other than
    `train_nimg`, `test_nimg`, `cache_path` and `verbose`, together with
    the name of the generation scheme. Data generated with different
    parameters is therefore cached separately, and a change of any of
    those parameters results in generation of new data rather than an
    attempt to use data that does not match the request. The parameters
    are recorded in a `params.json` file alongside the data.

    The data is cached as a single undifferentiated pool of images, in a
    `pool.npz` file in `.npz` format for convenient access via
    :func:`numpy.load`, each image labelled with its index in the
    generated stream. Since an image is determined by `seed` and its own
    index alone, as described in
    :func:`.distributed_data_generation`, the pool may be extended as
    larger requests are made: a request for data the pool does not hold
    generates only the images that are missing from it.

    The training and testing partitions are selected from the pool on
    loading, from disjoint residues of its indices as described in
    :func:`partition_indices`, so that the content of each depends only
    on the number of images requested for it. The name of this scheme is
    itself part of the cache key, so that data cached under an earlier
    one is not read.

    Args:
        train_nimg: Number of images required for training.
        test_nimg: Number of images required for testing.
        size: Size of reconstruction images.
        nproj: Number of CT views.
        imgfunc: Function for generating the input images.
        seed: Seed for data generation.
        cache_path: Directory in which generated data is saved.
            Default: ``None``.
        verbose: Flag indicating whether to print status messages.
            Default: ``False``.

    Returns:
       tuple: A tuple (trdt, ttdt) containing:

           - **trdt** : (Dictionary): Collection of images (key `img`),
               sinograms (key `sino`) and filtered back projections
               (key `fbp`) for training.
           - **ttdt** : (Dictionary): Collection of images (key `img`),
               sinograms (key `sino`) and filtered back projections
               (key `fbp`) for testing.
    """
    # Construct cache path for the requested data generation parameters.
    key_params = {
        "size": size,
        "nproj": nproj,
        "imgfunc": imgfunc,
        "seed": seed,
        "scheme": DATA_SCHEME,
    }
    family = f"ct_{_imgfunc_cache_tag(imgfunc)}"
    data_dir, data_dir_display = get_data_cache_dir(family, key_params, cache_path)
    npz_pool_file = os.path.join(data_dir, "pool.npz")
    if verbose:
        base_path, base_path_display = get_cache_path(cache_path)
        print_legacy_cache_warning(
            base_path, ("ct_foam2_train.npz", "ct_foam2_test.npz"), base_path_display
        )

    train_indices = partition_indices(TRAIN_PARTITION, train_nimg)
    test_indices = partition_indices(TEST_PARTITION, test_nimg)

    pool = read_data_pool(npz_pool_file)
    if pool is not None:
        # Check image size
        if pool["img"].shape[1] != size:
            runtime_error_scalar("size", "cached data", size, pool["img"].shape[1])
        # Check number of projections
        if pool["sino"].shape[1] != nproj:
            runtime_error_scalar("views", "cached data", nproj, pool["sino"].shape[1])

    # Generate whichever of the required images the cached pool does not already hold, and
    # add them to it. Since each image is determined by its own index in the generated
    # stream, those already cached need not be generated again.
    missing = pool_missing_indices(pool, train_indices + test_indices)
    if missing:
        img, sino, fbp = generate_ct_data(
            missing,
            size,
            nproj,
            imgfunc=imgfunc,
            seed=seed,
            verbose=verbose,
        )
        pool = extend_data_pool(pool, missing, {"img": img, "sino": sino, "fbp": fbp})
        os.makedirs(data_dir, exist_ok=True)
        write_data_cache_params(data_dir, key_params)
        np.savez(npz_pool_file, **pool)

    assert pool is not None  # guaranteed by the generation above when it was None
    trsel = pool_positions(pool, train_indices)
    ttsel = pool_positions(pool, test_indices)
    trdt: CTDataSetDict = {
        "img": pool["img"][trsel],
        "sino": pool["sino"][trsel],
        "fbp": pool["fbp"][trsel],
    }
    ttdt: CTDataSetDict = {
        "img": pool["img"][ttsel],
        "sino": pool["sino"][ttsel],
        "fbp": pool["fbp"][ttsel],
    }

    if verbose:
        if missing:
            print_output_path(data_dir_display)
        else:
            print_input_path(data_dir_display)
        print_data_size("training", trdt["img"].shape[0])
        print_data_size("testing ", ttdt["img"].shape[0])
        print_data_range("images  ", trdt["img"])
        print_data_range("sinogram", trdt["sino"])
        print_data_range("FBP     ", trdt["fbp"])

    return trdt, ttdt


def load_blur_data(
    train_nimg: int,
    test_nimg: int,
    size: int,
    blur_kernel: Array,
    noise_sigma: float,
    imgfunc: Callable = generate_foam1_images,
    seed: int = 4321,
    cache_path: Optional[str] = None,
    verbose: bool = False,
) -> Tuple[DataSetDict, ...]:  # pragma: no cover
    """Load or generate blurred data based on xdesign foam structures.

    Load or generate blurred data for training of machine learning
    network models. If cached data generated with the same parameters
    exists, and enough data of the requested size is available, data is
    loaded and returned.

    Data is cached in a `dcnv_<tag>/<key>` subdirectory of
    `cache_path`, where `tag` is derived from `imgfunc` (`foam1` for
    the default image generator; see :func:`_imgfunc_cache_tag`) and
    `key` is the :func:`data_cache_key` of the parameters determining
    the content of the data: all of the parameters of this function
    other than `train_nimg`, `test_nimg`, `cache_path` and `verbose`,
    together with the name of the generation scheme. Data generated
    with different parameters is therefore cached separately, and a
    change of any of those parameters results in generation of new data
    rather than an attempt to use data that does not match the request.
    The parameters are recorded in a `params.json` file alongside the
    data. Note that
    `blur_kernel` is compared via the cache key, which is computed from
    the kernel values cast to :attr:`~numpy.float32`, and therefore
    distinguishes between kernels that differ by less than the
    tolerance of an approximate comparison.

    As in :func:`load_ct_data`, the data is cached as a single
    undifferentiated pool of images in a `pool.npz` file, each labelled
    with its index in the generated stream, so that a request for data
    the pool does not hold generates only the images missing from it,
    and the training and testing partitions are selected from the pool
    on loading, from disjoint residues of its indices as described in
    :func:`partition_indices`. The name of this scheme is itself part of
    the cache key, so that data cached under an earlier one is not read.

    Args:
        train_nimg: Number of images required for training.
        test_nimg: Number of images required for testing.
        size: Size of reconstruction images.
        blur_kernel: Kernel for blurring the generated images.
        noise_sigma: Level of additive Gaussian noise to apply.
        imgfunc: Function for generating the input images.
        seed: Seed for data generation.
        cache_path: Directory in which generated data is saved.
            Default: ``None``.
        verbose: Flag indicating whether to print status messages.
            Default: ``False``.

    Returns:
       tuple: A tuple (train_ds, test_ds) containing:

           - **train_ds** : Dictionary of training data (includes images
                            and labels).
           - **test_ds** : Dictionary of testing data (includes images
                           and labels).
    """
    # Construct cache path for the requested data generation parameters.
    key_params = {
        "size": size,
        "blur_kernel": blur_kernel,
        "noise_sigma": noise_sigma,
        "imgfunc": imgfunc,
        "seed": seed,
        "scheme": DATA_SCHEME,
    }
    family = f"dcnv_{_imgfunc_cache_tag(imgfunc)}"
    data_dir, data_dir_display = get_data_cache_dir(family, key_params, cache_path)
    npz_pool_file = os.path.join(data_dir, "pool.npz")
    if verbose:
        base_path, base_path_display = get_cache_path(cache_path)
        print_legacy_cache_warning(
            base_path, ("dcnv_foam1_train.npz", "dcnv_foam1_test.npz"), base_path_display
        )

    train_indices = partition_indices(TRAIN_PARTITION, train_nimg)
    test_indices = partition_indices(TEST_PARTITION, test_nimg)

    pool = read_data_pool(npz_pool_file)
    if pool is not None:
        # Check the parameters stored alongside the pool, and remove them from it so that it
        # holds only per-image arrays.
        noise_cached = pool.pop("noise")
        blur_cached = pool.pop("blur").astype(np.float32)
        if pool["image"].shape[1] != size:
            runtime_error_scalar("size", "cached data", size, pool["image"].shape[1])
        if noise_cached != noise_sigma:
            runtime_error_scalar("noise", "cached data", noise_sigma, noise_cached)
        if not np.allclose(blur_kernel, blur_cached):
            runtime_error_array("blur", "cached data", np.abs(blur_kernel - blur_cached).max())
        # Convert arrays to float32.
        pool["image"] = pool["image"].astype(np.float32)
        pool["label"] = pool["label"].astype(np.float32)

    # Generate whichever of the required images the cached pool does not already hold, and
    # add them to it. Since each image is determined by its own index in the generated
    # stream, those already cached need not be generated again.
    missing = pool_missing_indices(pool, train_indices + test_indices)
    if missing:
        img, blrn = generate_blur_data(
            missing,
            size,
            blur_kernel,
            noise_sigma,
            imgfunc=imgfunc,
            seed=seed,
            verbose=verbose,
        )
        pool = extend_data_pool(pool, missing, {"image": blrn, "label": img})
        os.makedirs(data_dir, exist_ok=True)
        write_data_cache_params(data_dir, key_params)
        np.savez(
            npz_pool_file,
            **pool,
            noise=noise_sigma,
            blur=blur_kernel.astype(np.float32),
        )

    assert pool is not None  # guaranteed by the generation above when it was None
    trsel = pool_positions(pool, train_indices)
    ttsel = pool_positions(pool, test_indices)
    train_ds: DataSetDict = {"image": pool["image"][trsel], "label": pool["label"][trsel]}
    test_ds: DataSetDict = {"image": pool["image"][ttsel], "label": pool["label"][ttsel]}

    if verbose:
        print_info(
            "out" if missing else "in",
            data_dir_display,
            train_ds["image"],
            train_ds["label"],
            test_ds["image"].shape[0],
        )

    return train_ds, test_ds


def load_foam_data(
    train_nimg: int,
    test_nimg: int,
    size: int,
    imgfunc: Callable = generate_foam2_images,
    seed: int = 12345,
    cache_path: Optional[str] = None,
    verbose: bool = False,
) -> Tuple[DataSetDict, ...]:  # pragma: no cover
    """
    Load or generate foam data.

    Load or generate foam data for training of machine learning network
    models. If cached data generated with the same parameters exists,
    and enough data of the requested size is available, data is loaded
    and returned.

    Data is cached in a `<tag>/<key>` subdirectory of `cache_path`,
    where `tag` is derived from `imgfunc` (`foam2` for the default
    image generator; see :func:`_imgfunc_cache_tag`) and `key` is the
    :func:`data_cache_key` of the parameters determining the content of
    the data: all of the parameters of this function other than
    `train_nimg`, `test_nimg`, `cache_path` and `verbose`, together with
    the name of the generation scheme. Data generated with different
    parameters is therefore cached separately, and a change of any of
    those parameters results in generation of new data rather than an
    attempt to use data that does not match the request. The parameters
    are recorded in a `params.json` file alongside the data.

    The data is cached as a single undifferentiated pool of images, in a
    `pool.npz` file in `.npz` format for convenient access via
    :func:`numpy.load`, each image labelled with its index in the
    generated stream. Since an image is determined by `seed` and its own
    index alone, as described in
    :func:`.distributed_data_generation`, the pool may be extended as
    larger requests are made: a request for data the pool does not hold
    generates only the images that are missing from it.

    As in :func:`load_ct_data`, the data is cached as a single
    undifferentiated pool of images in a `pool.npz` file, each labelled
    with its index in the generated stream, so that a request for data
    the pool does not hold generates only the images missing from it,
    and the training and testing partitions are selected from the pool
    on loading, from disjoint residues of its indices as described in
    :func:`partition_indices`. The name of this scheme is itself part of
    the cache key, so that data cached under an earlier one is not read.

    Args:
        train_nimg: Number of images required for training.
        test_nimg: Number of images required for testing.
        size: Size of images.
        imgfunc: Function for generating the images.
        seed: Seed for data generation.
        cache_path: Directory in which generated data is saved.
            Default: ``None``.
        verbose: Flag indicating whether to print status messages.
            Default: ``False``.

    Returns:
        tuple: A tuple (train_ds, test_ds) containing:

            - **train_ds** : Dictionary of training data (includes only images).
            - **test_ds** : Dictionary of testing data (includes only images).
    """

    # Construct cache path for the requested data generation parameters.
    key_params = {
        "size": size,
        "imgfunc": imgfunc,
        "seed": seed,
        "scheme": DATA_SCHEME,
    }
    family = f"{_imgfunc_cache_tag(imgfunc)}"
    data_dir, data_dir_display = get_data_cache_dir(family, key_params, cache_path)
    npz_pool_file = os.path.join(data_dir, "pool.npz")

    train_indices = partition_indices(TRAIN_PARTITION, train_nimg)
    test_indices = partition_indices(TEST_PARTITION, test_nimg)

    pool = read_data_pool(npz_pool_file)
    if pool is not None:
        # Check image size
        if pool["image"].shape[1] != size:
            runtime_error_scalar("size", "cached data", size, pool["image"].shape[1])

    # Generate whichever of the required images the cached pool does not already hold, and
    # add them to it. Since each image is determined by its own index in the generated
    # stream, those already cached need not be generated again.
    missing = pool_missing_indices(pool, train_indices + test_indices)
    if missing:
        img = generate_foam_data(missing, size, imgfunc, seed)
        pool = extend_data_pool(pool, missing, {"image": img})
        os.makedirs(data_dir, exist_ok=True)
        write_data_cache_params(data_dir, key_params)
        np.savez(
            npz_pool_file,
            **pool,
        )
    assert pool is not None  # guaranteed by the generation above when it was None
    trsel = pool_positions(pool, train_indices)
    ttsel = pool_positions(pool, test_indices)
    train_ds: DataSetDict = {"image": pool["image"][trsel]}
    test_ds: DataSetDict = {"image": pool["image"][ttsel]}

    if verbose:
        print_info(
            "out" if missing else "in",
            data_dir_display,
            train_ds["image"],
            train_ds["image"],
            test_ds["image"].shape[0],
        )

    return train_ds, test_ds


def load_image_data(
    train_nimg: int,
    test_nimg: int,
    size: int,
    gray_flag: bool,
    data_mode: str = "dn",
    cache_path: Optional[str] = None,
    verbose: bool = False,
    noise_level: float = 0.1,
    noise_range: bool = False,
    transf: Optional[Callable] = None,
    stride: Optional[int] = None,
    augment: bool = False,
    data_tag: Optional[str] = None,
) -> Tuple[DataSetDict, ...]:  # pragma: no cover
    """Load or load and preprocess image data.

    Load or load and preprocess image data for training of neural
    network models. The original source is the BSDS500 data from the
    Berkeley Segmentation Dataset and Benchmark project. Depending on
    the intended applications, different preprocessings can be performed
    to the source data.

    If cached data generated with the same parameters exists, and
    enough images were sampled, data is loaded and returned.

    Data is cached in a `<data_mode>_bsds/<key>` subdirectory of
    `cache_path`, where `key` is the :func:`data_cache_key` of the
    parameters determining the content of the data, i.e. all of the
    parameters of this function other than `train_nimg`, `test_nimg`,
    `cache_path` and `verbose`. Data generated with different
    parameters is therefore cached separately, and a change of any of
    those parameters results in generation of new data rather than an
    attempt to use data that does not match the request. The parameters
    are recorded in a `params.json` file alongside the data.

    Since `transf` is a callable, it can only be represented in the
    cache key by its qualified name, which does not distinguish between
    distinct instances of the same callable class. The `data_tag`
    parameter, which is included in the cache key, should be used to
    distinguish between data generated by different instances of the
    same `transf` class.

    If no cached data is found for the requested parameters, or not
    enough images were sampled and stored in the cache, a new data set
    is generated and cached. The data is stored in `.npz` format for
    convenient access via :func:`numpy.load`, in two distinct files,
    `train.npz` and `test.npz`, to keep separated training and testing
    partitions. The `data_mode` component of the cache path is `dn` for
    a denoising problem or `dcnv` for a deconvolution problem. Other
    types of pre-processings may be specified via the `transf`
    operator.

    Args:
        train_nimg: Number of images required for sampling training data.
        test_nimg: Number of images required for sampling testing data.
        size: Size of reconstruction images.
        gray_flag: Flag to indicate if gray scale images or color
            images. When ``True`` gray scale images are used.
        data_mode: Type of image problem. Options are: `dn` for
            denoising, `dcnv` for deconvolution.
        cache_path: Directory in which processed data is saved.
            Default: ``None``.
        verbose: Flag indicating whether to print status messages.
            Default: ``False``.
        noise_level: Standard deviation of the Gaussian noise.
        noise_range: Flag to indicate if a fixed or a random standard
            deviation must be used. Default: ``False`` i.e. fixed
            standard deviation given by `noise_level`.
        transf: Operator for blurring or other non-trivial
            transformations. Should be able to handle batched (NHWC)
            data. Default: ``None``.
        stride: Stride between patch origins (indexed from left-top
            corner). Default: 0 (i.e. no stride, only one patch per
            image).
        augment: Augment training data set by flip and 90 degrees
            rotation. Default: ``False`` (i.e. no augmentation).
        data_tag: Optional string included in the cache key, for
            distinguishing between data generated by different
            instances of the same `transf` class. Default: ``None``.

    Returns:
       tuple: A tuple (train_ds, test_ds) containing:

           - **train_ds** : (DataSetDict): Dictionary of training data
                            (includes images and labels).
           - **test_ds** : (DataSetDict): Dictionary of testing data
                           (includes images and labels).
    """
    # Set default cache path if not specified
    cache_path, cache_path_display = get_cache_path(cache_path)

    # Construct cache path for the requested data generation parameters.
    key_params = {
        "size": size,
        "gray_flag": gray_flag,
        "data_mode": data_mode,
        "noise_level": noise_level,
        "noise_range": noise_range,
        "transf": transf,
        "stride": stride,
        "augment": augment,
        "data_tag": data_tag,
        "test_split": IMAGE_DATA_TEST_SPLIT,
        "seed": IMAGE_DATA_SEED,
    }
    data_dir, data_dir_display = get_data_cache_dir(data_mode + "_bsds", key_params, cache_path)
    npz_train_file = os.path.join(data_dir, "train.npz")
    npz_test_file = os.path.join(data_dir, "test.npz")
    if verbose:
        print_legacy_cache_warning(
            cache_path,
            (data_mode + "_bsds_train.npz", data_mode + "_bsds_test.npz"),
            cache_path_display,
        )

    if os.path.isfile(npz_train_file) and os.path.isfile(npz_test_file):
        # Load data and convert arrays to float32.
        trdt = np.load(npz_train_file)  # Training
        ttdt = np.load(npz_test_file)  # Testing
        train_in = trdt["image"].astype(np.float32)
        train_out = trdt["label"].astype(np.float32)
        test_in = ttdt["image"].astype(np.float32)
        test_out = ttdt["label"].astype(np.float32)

        if check_img_data_requirements(
            train_nimg,
            test_nimg,
            size,
            gray_flag,
            train_in.shape,
            test_in.shape,
            trdt["numimg"],
            ttdt["numimg"],
            verbose,
        ):

            train_ds: DataSetDict = {
                "image": train_in,
                "label": train_out,
            }
            test_ds: DataSetDict = {
                "image": test_in,
                "label": test_out,
            }
            if verbose:
                print_info(
                    "in",
                    data_dir_display,
                    train_ds["image"],
                    train_ds["label"],
                    test_ds["image"].shape[0],
                )

            return train_ds, test_ds

    # Check if BSDS data file exists, and if not, create the BSDS folder
    # (if necessary) and download the data. The data file, rather than
    # the folder, is checked for existence, since the folder may exist
    # without the data file if a previous download attempt failed.
    bsds_cache_path = os.path.join(cache_path, "BSDS")
    npz_file = os.path.join(bsds_cache_path, "bsds500.npz")
    if not os.path.isfile(npz_file):
        os.makedirs(bsds_cache_path, exist_ok=True)
        get_bsds_data(path=bsds_cache_path, verbose=verbose)
    # Load data, convert arrays to float32 and return
    # after pre-processing for specified data_mode.
    npz = np.load(npz_file)
    imgs_train = npz["imgstr"].astype(np.float32)
    imgs_test = npz["imgstt"].astype(np.float32)

    # Generate new data.
    if stride is None:
        multi = False
    else:
        multi = True

    config: ConfigImageSetDict = {
        "output_size": size,
        "stride": stride,
        "multi": multi,
        "augment": augment,
        "run_gray": gray_flag,
        "num_img": train_nimg,
        "test_num_img": test_nimg,
        "data_mode": data_mode,
        "noise_level": noise_level,
        "noise_range": noise_range,
        "test_split": IMAGE_DATA_TEST_SPLIT,
        "seed": IMAGE_DATA_SEED,
    }
    train_ds, test_ds = build_image_dataset(imgs_train, imgs_test, config, transf)
    # Store generated images.
    os.makedirs(data_dir, exist_ok=True)
    write_data_cache_params(data_dir, key_params)
    np.savez(
        npz_train_file,
        image=train_ds["image"],
        label=train_ds["label"],
        numimg=train_nimg,
    )
    np.savez(
        npz_test_file,
        image=test_ds["image"],
        label=test_ds["label"],
        numimg=test_nimg,
    )

    if verbose:
        print_info(
            "out",
            data_dir_display,
            train_ds["image"],
            train_ds["label"],
            test_ds["image"].shape[0],
        )

    return train_ds, test_ds


def check_img_data_requirements(
    train_nimg: int,
    test_nimg: int,
    size: int,
    gray_flag: bool,
    train_in_shp: Shape,
    test_in_shp: Shape,
    train_nimg_avail: int,
    test_nimg_avail: int,
    verbose: bool,
) -> bool:  # pragma: no cover
    """Check data loaded with respect to data requirements.

    Args:
        train_nimg: Number of images required for training data.
        test_nimg: Number of images required for testing data.
        size: Size of images requested.
        gray_flag: Flag to indicate if gray scale images or color images
            are requested. When ``True`` gray scale images are used,
            therefore, one channel is expected.
        train_in_shp: Shape of images/patches loaded as training data.
        test_in_shp: Shape of images/patches loaded as testing data.
        train_nimg_avail: Number of images available in loaded training
            image data.
        test_nimg_avail: Number of images available in loaded testing
            image data.
        verbose: Flag indicating whether to print status messages.

    Returns:
       ``True`` if the loaded image data satifies requirements of size,
       number of samples and number of channels and ``False`` otherwise.
    """
    # Check image size
    if train_in_shp[1] != size:
        runtime_error_scalar("size", "training", size, train_in_shp[1])
    if test_in_shp[1] != size:
        runtime_error_scalar("size", "testing ", size, test_in_shp[1])

    # Check gray scale or color images.
    C_train = train_in_shp[-1]
    C_test = test_in_shp[-1]
    if gray_flag:
        C = 1
    else:
        C = 3
    if C_train != C:
        runtime_error_scalar("channels", "training", C, C_train)
    if C_test != C:
        runtime_error_scalar("channels", "testing ", C, C_test)

    # Check that enough images were sampled.
    if train_nimg_avail >= train_nimg:
        if test_nimg_avail >= test_nimg:
            return True

        elif verbose:
            print_data_warning("testing ", test_nimg, test_nimg_avail)
    elif verbose:
        print_data_warning("training", train_nimg, train_nimg_avail)

    return False


def print_input_path(path_display: str) -> None:  # pragma: no cover
    """Display path from where data is being loaded.

    Args:
        path_display: Path for loading data.
    """
    print(f"Data read from path: {path_display}")


def print_output_path(path_display: str) -> None:  # pragma: no cover
    """Display path where data is being stored.

    Args:
        path_display: Path for storing data.
    """
    print(f"Storing data in path: {path_display}")


def print_data_range(idstring: str, data: Array) -> None:  # pragma: no cover
    """Display min and max values of given data array.

    Args:
        idstring: Data descriptive string.
        data: Array to compute min and max.
    """
    print(f"Data range --{idstring}--  Min: {data.min():>5.2f}  " f"Max: {data.max():>5.2f}")


def print_data_size(idstring: str, size: int) -> None:  # pragma: no cover
    """Display integer given.

    Args:
        idstring: Data descriptive string.
        size: Integer representing size of a set.
    """
    print(f"Set --{idstring}-- size: {size}")


def print_info(
    iomode: str, path_display: str, train_in: Array, train_out: Array, test_size: int
) -> None:  # pragma: no cover
    """Display information related to data input/output.

    Args:
        iomode: Identification of input (load) or ouput (save)
            operation.
        path_display: Input or output path.
        train_in: Input features in training set.
        train_out: Outputs in training set.
        test_size: Size of testing set.
    """
    if iomode == "in":
        print_input_path(path_display)
    else:
        print_output_path(path_display)
    print_data_size("training", train_in.shape[0])
    print_data_size("testing ", test_size)
    print_data_range(" images ", train_in)
    print_data_range(" labels ", train_out)


def print_data_warning(idstring: str, requested: int, available: int) -> None:  # pragma: no cover
    """Display warning related to data size demands not satisfied.

    Args:
        idstring: Data descriptive string.
        requested: Size of data set requested.
        available: Size of data set available.
    """
    print(
        f"Not enough images sampled in {idstring} file. "
        f"Requested: {requested}  Available: {available}"
    )


def retrain_requested() -> bool:
    """Determine whether forced retraining has been requested.

    Checks the ``SCICO_ML_RETRAIN`` environment variable, intended to let
    a script such as :mod:`examples.makenotebooks` signal that cached
    trained models should be ignored and training performed from
    scratch, e.g. so that a regenerated notebook includes the training
    run details rather than silently reusing a previous result.

    Returns:
        ``True`` if ``SCICO_ML_RETRAIN`` is set to ``1``, ``true``, or
        ``yes`` (case insensitive), ``False`` otherwise, including when
        it is unset.
    """
    return os.environ.get("SCICO_ML_RETRAIN", "").lower() in ("1", "true", "yes")


def runtime_error_scalar(
    type: str, idstring: str, requested: Union[int, float], available: Union[int, float]
) -> NoReturn:
    """Raise run time error related to unsatisfied scalar parameter request.

    Raise run time error related to scalar parameter request not satisfied
    in available data.

    Args:
        type: Type of parameter in the request.
        idstring: Data descriptive string.
        requested: Parameter value requested.
        available: Parameter value available in data.
    """
    raise RuntimeError(
        f"Requested value of argument '{type}' does not match value "
        f"read from {idstring} file. Requested: {requested}  Available: "
        f"{available}.\nDelete cache and check data source."
    )


def runtime_error_array(type: str, idstring: str, maxdiff: float) -> NoReturn:
    """Raise run time error related to unsatisfied array parameter request.

    Raise run time error related to array parameter request not satisfied
    in available data.

    Args:
        type: Type of parameter in the request.
        idstring: Data descriptive string.
        maxdiff: Maximum error between requested and available array
           entries.
    """
    raise RuntimeError(
        f"Requested value of argument '{type}' does not match value "
        f"read from {idstring} file. Maximum array difference: "
        f"{maxdiff:>5.3f}.\nDelete cache and check data source."
    )
