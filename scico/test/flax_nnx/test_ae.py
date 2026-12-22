import numpy as np

import jax.numpy as jnp

import pytest

from flax import nnx
from scico.flax_nnx.autoencoders.autoencoders import (
    ConvAutoEncoder,
    ConvDecoder,
    ConvEncoder,
    MLPAutoEncoder,
    MLPDecoder,
    MLPEncoder,
)


class TestSet:
    def setup_method(self, setup_method):
        self.N = 128  # signal size
        self.chn = 1  # number of channels
        self.bsize = 16  # batch size

        # Dummy architecture configuration
        self.widths_encoder = (20, 10)
        self.dim_latent = 4
        self.widths_decoder = (10, 20)
        self.filters_encoder = (16, 8)
        self.filters_decoder = (8, 16)
        self.shape_latent = (4, 4, 4)

    def test_mlpencoder_default(self):
        try:
            mlpencoder = MLPEncoder(
                dim_in=self.N,
                widths_encoder=self.widths_encoder,
                dim_latent=self.dim_latent,
                rngs=nnx.Rngs(np.random.randint(10)),
            )
        except Exception as e:
            print(e)
            assert 0

    def test_mlpdecoder_default(self):
        try:
            mlpdecoder = MLPDecoder(
                dim_latent=self.dim_latent,
                widths_decoder=self.widths_encoder,
                shape_out=(self.N, self.N, self.chn),
                rngs=nnx.Rngs(np.random.randint(10)),
            )
        except Exception as e:
            print(e)
            assert 0

    def test_mlpae_default(self):
        try:
            mlpae = MLPAutoEncoder(
                dim_in=self.N,
                widths_encoder=self.widths_encoder,
                dim_latent=self.dim_latent,
                widths_decoder=self.widths_encoder,
                shape_out=(self.N, self.N, self.chn),
                rngs=nnx.Rngs(np.random.randint(10)),
            )
        except Exception as e:
            print(e)
            assert 0

    def test_convencoder_default(self):
        try:
            convencoder = ConvEncoder(
                shape_in=(self.N, self.N),
                channels=self.chn,
                filters_encoder=self.filters_encoder,
                rngs=nnx.Rngs(np.random.randint(10)),
            )
        except Exception as e:
            print(e)
            assert 0

    @pytest.mark.parametrize(
        "filters_encoder, shape_in, strides",
        (
            ((16, 8, 4), (32, 32), (2, 2)),
            ((16, 8, 4), (27, 27), (3, 3)),
            ((16, 8, 4), (31, 31), (2, 2)),
            ((16, 8, 4), (31, 31), (3, 3)),
            ((16, 8, 4), (30, 20), (2, 3)),
        ),
    )
    @pytest.mark.parametrize("flat_latent", (False, True))
    def test_convencoder_shape_latent(self, filters_encoder, shape_in, strides, flat_latent):
        # Regression test for #704: shape_latent must match the actual
        # convolutional output shape for an encoder with other than two
        # layers, for strides other than 2, for input shapes that are not
        # divisible by the strides, and for different strides on each axis.
        convencoder = ConvEncoder(
            shape_in=shape_in,
            channels=self.chn,
            filters_encoder=filters_encoder,
            flat_latent=flat_latent,
            dim_latent=self.dim_latent if flat_latent else 0,
            strides=strides,
            rngs=nnx.Rngs(np.random.randint(10)),
        )
        x = jnp.zeros((self.bsize,) + shape_in + (self.chn,))
        y = convencoder(x)
        if flat_latent:
            # The latent representation is flattened and then mapped to
            # dim_latent by a linear layer whose input size is derived from
            # shape_latent, so a call only succeeds if shape_latent is correct.
            assert y.shape == (self.bsize, self.dim_latent)
        else:
            assert y.shape[1:] == convencoder.shape_latent

    def test_convdecoder_default(self):
        try:
            convdecoder = ConvDecoder(
                filters_decoder=self.filters_decoder,
                shape_latent=self.shape_latent,
                channels=self.chn,
                rngs=nnx.Rngs(np.random.randint(10)),
            )
        except Exception as e:
            print(e)
            assert 0

    def test_convae_default(self):
        try:
            convae = ConvAutoEncoder(
                shape_in=(self.N, self.N),
                channels=self.chn,
                filters_encoder=self.filters_encoder,
                filters_decoder=self.filters_decoder,
                rngs=nnx.Rngs(np.random.randint(10)),
            )
        except Exception as e:
            print(e)
            assert 0
