import json
import os
import tempfile

import numpy as np

import jax

import pytest

from scico import random
from scico.flax.examples import examples as examples_module
from scico.flax.examples.data_generation import (
    device_count_multiple,
    distributed_data_generation,
    generate_blur_data,
    generate_ct_data,
    generate_foam1_images,
    generate_foam2_images,
    have_ray,
    have_xdesign,
)
from scico.flax.examples.data_preprocessing import (
    CenterCrop,
    PaddedCircularConvolve,
    PositionalCrop,
    RandomNoise,
    build_image_dataset,
    flip,
    preprocess_images,
    rotation90,
)
from scico.flax.examples.examples import (
    TEST_SEED_OFFSET,
    _imgfunc_cache_tag,
    clear_data_cache,
    data_cache_key,
    get_cache_path,
    get_data_cache_dir,
    list_data_cache,
    load_blur_data,
    load_ct_data,
    runtime_error_array,
    runtime_error_scalar,
    write_data_cache_params,
)
from scico.flax.examples.typed_dict import ConfigImageSetDict
from scico.typing import Shape

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

# These tests are for the scico.flax.examples module, NOT the example scripts


@pytest.mark.skipif(not have_xdesign, reason="xdesign package not installed")
def test_foam1_gen():
    seed = 4444
    N = 32
    ndata = 2

    dt = generate_foam1_images(seed, N, ndata)
    assert dt.shape == (ndata, N, N, 1)


@pytest.mark.skipif(not have_xdesign, reason="xdesign package not installed")
def test_foam2_gen():
    seed = 4321
    N = 32
    ndata = 2

    dt = generate_foam2_images(seed, N, ndata)
    assert dt.shape == (ndata, N, N, 1)


@pytest.mark.skipif(not have_ray, reason="ray package not installed")
def test_distdatagen():
    N = 16
    nimg = 8

    def random_data_gen(seed, N, ndata):
        np.random.seed(seed)
        dt = np.random.randn(ndata, N, N, 1)
        return dt

    dt = distributed_data_generation(random_data_gen, N, nimg)
    assert dt.ndim == 4
    assert dt.shape == (nimg, N, N, 1)


@pytest.mark.skipif(
    not have_ray or not have_xdesign,
    reason="ray or xdesign package not installed",
)
def test_ct_data_generation():
    N = 32
    nimg = 8
    nproj = 45

    def random_img_gen(seed, size, ndata):
        np.random.seed(seed)
        shape = (ndata, size, size, 1)
        return np.random.randn(*shape)

    img, sino, fbp = generate_ct_data(nimg, N, nproj, imgfunc=random_img_gen)
    assert img.shape == (nimg, N, N, 1)
    assert sino.shape == (nimg, nproj, sino.shape[2], 1)
    assert fbp.shape == (nimg, N, N, 1)


@pytest.mark.skipif(
    not have_ray or not have_xdesign,
    reason="ray or xdesign package not installed",
)
@pytest.mark.parametrize("nimg", [1, 3, 8, 9])
def test_ct_data_generation_count(nimg):
    # At least the requested number of images must be generated, whether or not that number
    # is a multiple of the device count, and the number generated must be a multiple of it,
    # as required by the sharding of the parallel path.
    N = 32
    nproj = 45

    def random_img_gen(seed, size, ndata):
        np.random.seed(seed)
        return np.random.randn(ndata, size, size, 1)

    img, sino, fbp = generate_ct_data(nimg, N, nproj, imgfunc=random_img_gen)
    assert img.shape[0] >= nimg
    assert img.shape[0] % jax.device_count() == 0
    assert sino.shape[0] == img.shape[0]
    assert fbp.shape[0] == img.shape[0]


@pytest.mark.skipif(not have_ray or not have_xdesign, reason="ray or xdesign package not installed")
def test_blur_data_generation():
    N = 32
    nimg = 8
    n = 3  # convolution kernel size
    blur_kernel = np.ones((n, n), dtype=np.float32) / (n * n)

    def random_img_gen(seed, size, ndata):
        np.random.seed(seed)
        shape = (ndata, size, size, 1)
        return np.random.randn(*shape)

    img, blurn = generate_blur_data(nimg, N, blur_kernel, noise_sigma=0.01, imgfunc=random_img_gen)
    assert img.shape == (nimg, N, N, 1)
    assert blurn.shape == (nimg, N, N, 1)


@pytest.mark.skipif(not have_ray or not have_xdesign, reason="ray or xdesign package not installed")
@pytest.mark.parametrize("nimg", [1, 3, 8, 9])
def test_blur_data_generation_count(nimg):
    # As for the CT data: at least the number requested, and a multiple of the device count.
    N = 32
    n = 3
    blur_kernel = np.ones((n, n)) / (n * n)

    def random_img_gen(seed, size, ndata):
        np.random.seed(seed)
        return np.random.randn(ndata, size, size, 1)

    img, blurn = generate_blur_data(nimg, N, blur_kernel, 0.01, imgfunc=random_img_gen)
    assert img.shape[0] >= nimg
    assert img.shape[0] % jax.device_count() == 0
    assert blurn.shape[0] == img.shape[0]


def test_rotation90():
    N = 128
    x, key = random.randn((N, N), seed=4321)
    x2, key = random.randn((10, N, N, 1), key=key)
    x_rot = rotation90(x)
    x2_rot = rotation90(x2)

    np.testing.assert_allclose(x_rot, np.swapaxes(x, 0, 1), rtol=1e-5)
    np.testing.assert_allclose(x2_rot, np.swapaxes(x2, 1, 2), rtol=1e-5)


def test_flip():
    N = 128
    x, key = random.randn((N, N), seed=4321)
    x2, key = random.randn((10, N, N, 1), key=key)
    x_flip = flip(x)
    x2_flip = flip(x2)

    np.testing.assert_allclose(x_flip, x[:, ::-1, ...], rtol=1e-5)
    np.testing.assert_allclose(x2_flip, x2[..., ::-1, :], rtol=1e-5)


@pytest.mark.parametrize("output_size", [128, (128, 128), (128, 64)])
def test_center_crop(output_size):
    N = 256
    x, key = random.randn((N, N), seed=4321)
    if isinstance(output_size, int):
        ccrop = CenterCrop(output_size)
    else:
        shp: Shape = output_size
        ccrop = CenterCrop(shp)

    x_crop = ccrop(x)
    if isinstance(output_size, int):
        assert x_crop.shape[0] == output_size
        assert x_crop.shape[1] == output_size
    else:
        assert x_crop.shape == output_size


@pytest.mark.parametrize("output_size", [128, (128, 128), (128, 64)])
def test_positional_crop(output_size):
    N = 256
    x, key = random.randn((N, N), seed=4321)
    top, key = random.randint(shape=(1,), minval=0, maxval=N - 128, key=key)
    left, key = random.randint(shape=(1,), minval=0, maxval=N - 128, key=key)
    pcrop = PositionalCrop(output_size)

    x_crop = pcrop(x, top[0], left[0])
    if isinstance(output_size, int):
        assert x_crop.shape[0] == output_size
        assert x_crop.shape[1] == output_size
    else:
        assert x_crop.shape == output_size


@pytest.mark.parametrize("range_flag", [False, True])
def test_random_noise1(range_flag):
    N = 128
    x, key = random.randn((N, N), seed=4321)
    noise = RandomNoise(0.1, range_flag)
    xn = noise(x)
    x2, key = random.randn((10, N, N, 1), key=key)
    xn2 = noise(x2)

    assert x.shape == xn.shape
    assert x2.shape == xn2.shape


@pytest.mark.parametrize("shape", [(128, 128), (128, 128, 3), (5, 128, 128, 1)])
def test_random_noise2(shape):
    x, key = random.randn(shape, seed=4321)
    noise = RandomNoise(0.1, True)
    xn = noise(x)

    assert x.shape == xn.shape


@pytest.mark.parametrize("output_size", [64, (64, 64)])
@pytest.mark.parametrize("gray_flag", [False, True])
@pytest.mark.parametrize("num_img_req", [None, 4])
def test_preprocess_images(output_size, gray_flag, num_img_req):

    num_img = 10
    N = 128
    C = 3
    shape = (num_img, N, N, C)
    images, key = random.randn(shape, seed=4444)

    stride = 1
    try:
        output = preprocess_images(
            images, output_size, gray_flag, num_img_req, multi_flag=False, stride=stride
        )
    except Exception as e:
        print(e)
        assert 0
    else:
        assert output.shape[1] == 64
        assert output.shape[2] == 64

        if gray_flag:
            assert output.shape[-1] == 1
        else:
            assert output.shape[-1] == C

        if num_img_req is None:
            assert output.shape[0] == num_img
        else:
            assert output.shape[0] == num_img_req


# 2 patches per side, and therefore 4 patches per image, specified both as a
# single stride for both axes and as a stride per axis
@pytest.mark.parametrize("stride", [64, (64, 64)])
def test_preprocess_images_multi_flag(stride):
    num_img = 10
    N = 128
    C = 3
    shape = (num_img, N, N, C)
    images, key = random.randn(shape, seed=4444)

    output_size = (64, 64)
    gray_flag = True
    num_img_req = 4

    try:
        output = preprocess_images(
            images, output_size, gray_flag, num_img_req, multi_flag=True, stride=stride
        )
    except Exception as e:
        print(e)
        assert 0
    else:
        assert output.shape[0] == (4 * num_img_req)
        assert output.shape[1] == 64
        assert output.shape[2] == 64
        assert output.shape[-1] == 1


class SetupTest:
    def __init__(self):
        # Data configuration
        self.dtconf: ConfigImageSetDict = {
            "seed": 0,
            "output_size": 64,
            "stride": 1,
            "multi": False,
            "augment": False,
            "run_gray": True,
            "num_img": 10,
            "test_num_img": 4,
            "data_mode": "dn",
            "noise_level": 0.01,
            "noise_range": False,
            "test_split": 0.1,
        }


@pytest.fixture(scope="module")
def testobj():
    yield SetupTest()


@pytest.mark.parametrize("augment", [False, True])
def test_build_image_dataset(testobj, augment):
    num_train = testobj.dtconf["num_img"]
    num_test = testobj.dtconf["test_num_img"]
    N = 128
    C = 3
    shape = (num_train, N, N, C)
    img_train, key = random.randn(shape, seed=4444)
    img_test, key = random.randn((num_test, N, N, C), key=key)

    dtconf = dict(testobj.dtconf)
    dtconf["augment"] = augment

    train_ds, test_ds = build_image_dataset(img_train, img_test, dtconf)
    assert train_ds["image"].shape == train_ds["label"].shape
    assert test_ds["image"].shape == test_ds["label"].shape
    assert test_ds["label"].shape[0] == num_test
    if augment:
        assert train_ds["label"].shape[0] == num_train * 3
    else:
        assert train_ds["label"].shape[0] == num_train


def test_padded_circular_convolve():
    N = 64
    C = 3
    kernel_size = 5
    blur_sigma = 2.1

    x, key = random.randn((N, N, C), seed=2468)

    pcc_op = PaddedCircularConvolve(N, C, kernel_size, blur_sigma)
    xblur = pcc_op(x)
    assert xblur.shape == x.shape


def test_runtime_error_scalar():
    with pytest.raises(RuntimeError):
        runtime_error_scalar("channels", "testing ", 3, 1)


def test_runtime_error_array():
    with pytest.raises(RuntimeError):
        runtime_error_array("channels", "testing ", 1e-2)


def test_default_cache_path():
    try:
        cache_path, cache_path_display = get_cache_path()
    except Exception as e:
        print(e)
        assert 0
    else:
        assert cache_path_display == "~/.cache/scico/examples/data"


def test_cache_path():
    try:
        temp_dir = tempfile.TemporaryDirectory()
        cache_path = os.path.join(temp_dir.name, ".cache")
        cache_path_, cache_path_display = get_cache_path(cache_path)
    except Exception as e:
        print(e)
        assert 0
    else:
        assert cache_path_ == cache_path
        assert cache_path_display == cache_path


def test_data_cache_key_type_distinction():
    # Values of distinct type that have the same string form must not be
    # conflated, in particular bool and int, since bool is an int subclass.
    keys = [
        data_cache_key({"a": True}),
        data_cache_key({"a": 1}),
        data_cache_key({"a": 1.0}),
        data_cache_key({"a": "1"}),
        data_cache_key({"a": None}),
    ]
    assert len(set(keys)) == len(keys)


def test_data_cache_key_param_order():
    # The key must not depend on the order in which parameters are specified.
    assert data_cache_key({"size": 32, "nproj": 45}) == data_cache_key({"nproj": 45, "size": 32})


def test_data_cache_key_param_change():
    base = {"size": 32, "nproj": 45, "noise": 0.1, "flag": False, "tag": None}
    key = data_cache_key(base)
    for name, value in (
        ("size", 64),
        ("nproj", 60),
        ("noise", 0.2),
        ("flag", True),
        ("tag", "variant"),
    ):
        changed = dict(base, **{name: value})
        assert data_cache_key(changed) != key
    # An additional parameter must also change the key.
    assert data_cache_key(dict(base, extra=1)) != key


def test_data_cache_key_length():
    assert len(data_cache_key({"size": 32})) == 10
    assert len(data_cache_key({"size": 32}, length=6)) == 6


def test_data_cache_key_array_precision():
    # The same kernel constructed at different floating point precisions must
    # yield the same key, as relied upon by the deconvolution example scripts.
    n = 3
    kernel64 = np.ones((n, n)) / (n * n)
    kernel32 = np.ones((n, n), dtype=np.float32) / (n * n)
    assert kernel64.dtype != kernel32.dtype
    assert data_cache_key({"kernel": kernel64}) == data_cache_key({"kernel": kernel32})


def test_data_cache_key_array_value():
    n = 3
    kernel = np.ones((n, n), dtype=np.float32) / (n * n)
    assert data_cache_key({"kernel": kernel}) != data_cache_key({"kernel": 2.0 * kernel})
    assert data_cache_key({"kernel": kernel}) != data_cache_key({"kernel": kernel.reshape(-1)})
    assert data_cache_key({"kernel": kernel}) != data_cache_key(
        {"kernel": np.ones((n + 2, n + 2), dtype=np.float32) / (n + 2) ** 2}
    )


def test_data_cache_key_callable():
    assert data_cache_key({"f": np.sqrt}) != data_cache_key({"f": np.square})
    assert data_cache_key({"f": np.sqrt}) == data_cache_key({"f": np.sqrt})
    assert data_cache_key({"f": np.sqrt}) != data_cache_key({"f": None})


def test_data_cache_key_sequence():
    assert data_cache_key({"stride": (2, 3)}) != data_cache_key({"stride": (3, 2)})
    assert data_cache_key({"stride": (2, 3)}) == data_cache_key({"stride": [2, 3]})
    assert data_cache_key({"stride": (2, 3)}) != data_cache_key({"stride": 2})


def test_get_data_cache_dir():
    temp_dir = tempfile.TemporaryDirectory()
    params = {"size": 32, "nproj": 45}
    data_dir, data_dir_display = get_data_cache_dir("ct_foam2", params, temp_dir.name)
    assert data_dir == os.path.join(temp_dir.name, "ct_foam2", data_cache_key(params))
    assert data_dir_display == data_dir
    # A change of parameters must select a different directory.
    other_dir, _ = get_data_cache_dir("ct_foam2", {"size": 64, "nproj": 45}, temp_dir.name)
    assert other_dir != data_dir
    assert os.path.dirname(other_dir) == os.path.dirname(data_dir)


def test_get_data_cache_dir_default_path():
    data_dir, data_dir_display = get_data_cache_dir("ct_foam2", {"size": 32})
    assert data_dir_display.startswith("~/.cache/scico/examples/data/ct_foam2")
    assert not data_dir.startswith("~")


def _custom_images(seed, size, ndata):
    pass


def test_imgfunc_cache_tag():
    assert _imgfunc_cache_tag(generate_foam1_images) == "foam1"
    assert _imgfunc_cache_tag(generate_foam2_images) == "foam2"
    assert _imgfunc_cache_tag(_custom_images) == "_custom"
    # Distinct non-default functions must not collapse to the same tag.
    assert _imgfunc_cache_tag(_custom_images) != _imgfunc_cache_tag(generate_foam1_images)


def make_data_cache_entry(cache_path, family, params):
    """Create a cache entry with the specified family and parameters."""
    data_dir, _ = get_data_cache_dir(family, params, cache_path)
    os.makedirs(data_dir)
    for name in ("train.npz", "test.npz"):
        np.savez(os.path.join(data_dir, name), img=np.zeros((2, 4, 4, 1), dtype=np.float32))
    write_data_cache_params(data_dir, params)
    return data_dir


def test_write_data_cache_params():
    temp_dir = tempfile.TemporaryDirectory()
    params = {"size": 32, "noise": 0.1, "flag": True, "f": np.sqrt}
    data_dir = make_data_cache_entry(temp_dir.name, "ct_foam2", params)
    with open(os.path.join(data_dir, "params.json")) as f:
        record = json.load(f)
    assert sorted(record.keys()) == sorted(params.keys())
    assert record["size"] == "int:32"
    assert record["flag"] == "bool:True"
    assert record["f"].startswith("callable:")


def test_list_data_cache():
    temp_dir = tempfile.TemporaryDirectory()
    assert list_data_cache(temp_dir.name) == []
    make_data_cache_entry(temp_dir.name, "ct_foam2", {"size": 32, "nproj": 45})
    make_data_cache_entry(temp_dir.name, "ct_foam2", {"size": 32, "nproj": 60})
    make_data_cache_entry(temp_dir.name, "dn_bsds", {"size": 40})
    listed = list_data_cache(temp_dir.name)
    assert len(listed) == 3
    assert [family for family, _, _ in listed] == ["ct_foam2", "ct_foam2", "dn_bsds"]
    assert all(size > 0 for _, _, size in listed)


def test_list_data_cache_ignores_other_content():
    # Cache path content that is not a data cache entry must not be listed. The
    # downloaded source image data is the case that matters.
    temp_dir = tempfile.TemporaryDirectory()
    bsds_path = os.path.join(temp_dir.name, "BSDS")
    os.makedirs(bsds_path)
    np.savez(os.path.join(bsds_path, "bsds500.npz"), imgstr=np.zeros((1, 4, 4, 3)))
    with open(os.path.join(temp_dir.name, "stray.npz"), "w") as f:
        f.write("not a cache entry")
    assert list_data_cache(temp_dir.name) == []


def test_clear_data_cache():
    temp_dir = tempfile.TemporaryDirectory()
    make_data_cache_entry(temp_dir.name, "ct_foam2", {"size": 32, "nproj": 45})
    make_data_cache_entry(temp_dir.name, "ct_foam2", {"size": 32, "nproj": 60})
    make_data_cache_entry(temp_dir.name, "dn_bsds", {"size": 40})
    bsds_path = os.path.join(temp_dir.name, "BSDS")
    os.makedirs(bsds_path)
    bsds_file = os.path.join(bsds_path, "bsds500.npz")
    np.savez(bsds_file, imgstr=np.zeros((1, 4, 4, 3)))

    removed = clear_data_cache(family="ct_foam2", cache_path=temp_dir.name)
    assert len(removed) == 2
    # An emptied family directory should not be left behind.
    assert not os.path.isdir(os.path.join(temp_dir.name, "ct_foam2"))
    assert [family for family, _, _ in list_data_cache(temp_dir.name)] == ["dn_bsds"]

    removed = clear_data_cache(cache_path=temp_dir.name)
    assert len(removed) == 1
    assert list_data_cache(temp_dir.name) == []
    # The downloaded source image data must never be deleted.
    assert os.path.isfile(bsds_file)


def test_clear_data_cache_key():
    temp_dir = tempfile.TemporaryDirectory()
    params = {"size": 32, "nproj": 45}
    make_data_cache_entry(temp_dir.name, "ct_foam2", params)
    make_data_cache_entry(temp_dir.name, "ct_foam2", {"size": 32, "nproj": 60})
    removed = clear_data_cache(key=data_cache_key(params), cache_path=temp_dir.name)
    assert len(removed) == 1
    remaining = list_data_cache(temp_dir.name)
    assert len(remaining) == 1
    assert remaining[0][1] != data_cache_key(params)


def test_clear_data_cache_no_match():
    temp_dir = tempfile.TemporaryDirectory()
    make_data_cache_entry(temp_dir.name, "ct_foam2", {"size": 32, "nproj": 45})
    assert clear_data_cache(family="dn_bsds", cache_path=temp_dir.name) == []
    assert clear_data_cache(key="0123456789", cache_path=temp_dir.name) == []
    assert len(list_data_cache(temp_dir.name)) == 1


def test_device_count_multiple():
    nproc = jax.device_count()
    assert device_count_multiple(0) == 0
    assert device_count_multiple(1) == nproc
    assert device_count_multiple(nproc) == nproc
    assert device_count_multiple(nproc + 1) == 2 * nproc
    for nimg in range(1, 4 * nproc):
        rounded = device_count_multiple(nimg)
        assert rounded >= nimg
        assert rounded % nproc == 0
        assert rounded - nimg < nproc


# Surplus returned by the generator stubs below, over the number of images requested of
# them. generate_ct_data and generate_blur_data generate a multiple of the device count, so
# any value is possible here; a fixed one keeps these tests independent of the device count
# of the process running them, which is 1 rather than 8, the module's XLA_FLAGS assignment
# coming too late to take effect.
STUB_SURPLUS = 3

# Default seeds of load_ct_data and load_blur_data respectively.
CT_SEED = 1234
BLUR_SEED = 4321


def stub_images(nimg, size, channels=1):
    """Build images whose values identify the generated set and the position within it.

    The value of every pixel of image `i` of a set generated for `nimg` images is
    ``1000 * nimg + i``, so that two sets generated for different numbers of images are
    distinguishable, as are the images within a set.
    """
    total = nimg + STUB_SURPLUS
    index = np.arange(total, dtype=np.float32).reshape((total, 1, 1, 1))
    return np.zeros((total, size, size, channels), dtype=np.float32) + 1000 * nimg + index


def fake_ct_generator(calls, nproj=45, det=19):
    """Build a stand-in for generate_ct_data that honours its image count contract."""

    def generate(nimg, size, nproj_=nproj, imgfunc=None, seed=0, verbose=False):
        calls.append((nimg, seed))
        img = stub_images(nimg, size)
        sino = stub_images(nimg, nproj)[:, :, :det]
        return img, sino, img.copy()

    return generate


def fake_blur_generator(calls):
    """Build a stand-in for generate_blur_data that honours its image count contract."""

    def generate(nimg, size, blur_kernel, noise_sigma, imgfunc=None, seed=0, verbose=False):
        calls.append((nimg, seed))
        img = stub_images(nimg, size)
        return img, img.copy()

    return generate


def test_load_ct_data_partition_seeds(monkeypatch):
    # The two partitions must be generated separately, each for the number of images
    # requested of it, the testing data from the offset seed.
    calls = []
    monkeypatch.setattr(examples_module, "generate_ct_data", fake_ct_generator(calls))
    temp_dir = tempfile.TemporaryDirectory()
    load_ct_data(5, 2, 16, 45, cache_path=temp_dir.name)
    assert calls == [(5, CT_SEED), (2, CT_SEED + TEST_SEED_OFFSET)]


def test_load_ct_data_discards_surplus(monkeypatch):
    # generate_ct_data generates a multiple of the device count, which may exceed the number
    # requested; the surplus must not be returned as additional images.
    calls = []
    monkeypatch.setattr(examples_module, "generate_ct_data", fake_ct_generator(calls))
    temp_dir = tempfile.TemporaryDirectory()
    trdt, ttdt = load_ct_data(5, 2, 16, 45, cache_path=temp_dir.name)
    assert trdt["img"].shape[0] == 5
    assert ttdt["img"].shape[0] == 2
    # Each partition must come from its own generated set, in order from its start.
    np.testing.assert_array_equal(trdt["img"][:, 0, 0, 0], [5000, 5001, 5002, 5003, 5004])
    np.testing.assert_array_equal(ttdt["img"][:, 0, 0, 0], [2000, 2001])


def test_load_ct_data_partitions_independent(monkeypatch):
    # The testing data must not depend on the number of training images requested. Were the
    # two partitions taken from a single generated set, the testing data would start at
    # train_nimg, and two runs differing only in train_nimg would see different testing data
    # despite sharing a cache key.
    calls = []
    monkeypatch.setattr(examples_module, "generate_ct_data", fake_ct_generator(calls))
    temp_dir = tempfile.TemporaryDirectory()
    _, ttdt_wide = load_ct_data(5, 2, 16, 45, cache_path=temp_dir.name)
    clear_data_cache(cache_path=temp_dir.name)
    _, ttdt_narrow = load_ct_data(3, 2, 16, 45, cache_path=temp_dir.name)
    for key in ttdt_wide:
        np.testing.assert_array_equal(ttdt_wide[key], ttdt_narrow[key])


def test_load_ct_data_cache_converges(monkeypatch):
    # A second call with the same parameters must be satisfied from the cache. Before the
    # generated count was rounded up to a multiple of the device count, the testing
    # partition could be written with fewer images than requested, so that the loader
    # reported too few images sampled and regenerated the data on every call.
    calls = []
    monkeypatch.setattr(examples_module, "generate_ct_data", fake_ct_generator(calls))
    temp_dir = tempfile.TemporaryDirectory()
    first = load_ct_data(5, 2, 16, 45, cache_path=temp_dir.name)
    assert len(calls) == 2
    second = load_ct_data(5, 2, 16, 45, cache_path=temp_dir.name)
    assert len(calls) == 2, "the second call regenerated the data"
    for part_first, part_second in zip(first, second):
        for key in part_first:
            np.testing.assert_array_equal(part_first[key], part_second[key])


def test_load_blur_data_partition_seeds(monkeypatch):
    calls = []
    monkeypatch.setattr(examples_module, "generate_blur_data", fake_blur_generator(calls))
    temp_dir = tempfile.TemporaryDirectory()
    kernel = np.ones((3, 3), dtype=np.float32) / 9.0
    load_blur_data(5, 2, 16, kernel, 0.01, cache_path=temp_dir.name)
    assert calls == [(5, BLUR_SEED), (2, BLUR_SEED + TEST_SEED_OFFSET)]


def test_load_blur_data_discards_surplus(monkeypatch):
    calls = []
    monkeypatch.setattr(examples_module, "generate_blur_data", fake_blur_generator(calls))
    temp_dir = tempfile.TemporaryDirectory()
    kernel = np.ones((3, 3), dtype=np.float32) / 9.0
    train_ds, test_ds = load_blur_data(5, 2, 16, kernel, 0.01, cache_path=temp_dir.name)
    assert train_ds["image"].shape[0] == 5
    assert test_ds["image"].shape[0] == 2
    np.testing.assert_array_equal(train_ds["image"][:, 0, 0, 0], [5000, 5001, 5002, 5003, 5004])
    np.testing.assert_array_equal(test_ds["image"][:, 0, 0, 0], [2000, 2001])


def test_load_blur_data_partitions_independent(monkeypatch):
    calls = []
    monkeypatch.setattr(examples_module, "generate_blur_data", fake_blur_generator(calls))
    temp_dir = tempfile.TemporaryDirectory()
    kernel = np.ones((3, 3), dtype=np.float32) / 9.0
    _, test_wide = load_blur_data(5, 2, 16, kernel, 0.01, cache_path=temp_dir.name)
    clear_data_cache(cache_path=temp_dir.name)
    _, test_narrow = load_blur_data(3, 2, 16, kernel, 0.01, cache_path=temp_dir.name)
    for key in test_wide:
        np.testing.assert_array_equal(test_wide[key], test_narrow[key])


def test_load_blur_data_cache_converges(monkeypatch):
    calls = []
    monkeypatch.setattr(examples_module, "generate_blur_data", fake_blur_generator(calls))
    temp_dir = tempfile.TemporaryDirectory()
    kernel = np.ones((3, 3), dtype=np.float32) / 9.0
    args = (5, 2, 16, kernel, 0.01)
    first = load_blur_data(*args, cache_path=temp_dir.name)
    assert len(calls) == 2
    second = load_blur_data(*args, cache_path=temp_dir.name)
    assert len(calls) == 2, "the second call regenerated the data"
    for part_first, part_second in zip(first, second):
        for key in part_first:
            np.testing.assert_array_equal(part_first[key], part_second[key])
