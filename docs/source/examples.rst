.. _example_notebooks:

Usage Examples
==============

.. toctree::
   :maxdepth: 1

.. include:: include/examplenotes.rst


Organized by Application
------------------------

.. toctree::
   :maxdepth: 1


Computed Tomography
^^^^^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/ct_abel_tv_admm
   examples/ct_abel_tv_admm_tune
   examples/ct_symcone_tv_padmm
   examples/ct_astra_noreg_pcg
   examples/ct_astra_3d_approx_tv_box_apgm
   examples/ct_astra_3d_tv_admm
   examples/ct_astra_3d_tv_padmm
   examples/ct_3d_tv_padmm
   examples/cl_tv_apgm
   examples/ct_tv_admm
   examples/ct_astra_tv_admm
   examples/ct_multi_tv_admm
   examples/ct_astra_weighted_tv_admm
   examples/ct_tv_consensus_admm
   examples/ct_svmbir_tv_multi
   examples/ct_svmbir_ppp_bm3d_admm_cg
   examples/ct_svmbir_ppp_bm3d_admm_prox
   examples/ct_modl_train_foam2
   examples/ct_odp_train_foam2
   examples/ct_unet_train_foam2
   examples/ct_projector_comparison_2d
   examples/ct_projector_comparison_3d

Deconvolution
^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/deconv_circ_tv_admm
   examples/deconv_circ_tv_admm_simple
   examples/deconv_tv_admm
   examples/deconv_tv_padmm
   examples/deconv_tv_admm_tune
   examples/deconv_microscopy_tv_admm
   examples/deconv_microscopy_tv_admm_shard
   examples/deconv_microscopy_allchn_tv_admm
   examples/deconv_ppp_bm3d_admm
   examples/deconv_ppp_bm3d_apgm
   examples/deconv_ppp_dncnn_admm
   examples/deconv_ppp_dncnn_padmm
   examples/deconv_ppp_bm4d_admm
   examples/deconv_modl_train_foam1
   examples/deconv_odp_train_foam1


Denoising
^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/denoise_l1tv_admm
   examples/denoise_ptv_pdhg
   examples/denoise_tv_admm
   examples/denoise_tv_apgm
   examples/denoise_tv_multi
   examples/denoise_approx_tv_multi
   examples/denoise_cplx_tv_nlpadmm
   examples/denoise_cplx_tv_pdhg
   examples/denoise_dncnn_universal


Sparse Coding
^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/sparsecode_nn_admm
   examples/sparsecode_nn_apgm
   examples/sparsecode_conv_admm
   examples/sparsecode_conv_md_admm
   examples/sparsecode_apgm
   examples/sparsecode_poisson_apgm


Miscellaneous
^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/demosaic_ppp_bm3d_admm
   examples/superres_ppp_dncnn_admm
   examples/diffusercam_tv_admm
   examples/video_rpca_admm
   examples/video_rpca_admm_separable
   examples/ct_datagen_foam2
   examples/deconv_datagen_bsds
   examples/deconv_datagen_foam1
   examples/denoise_datagen_bsds


Organized by Regularization
---------------------------

.. toctree::
   :maxdepth: 1

Plug and Play Priors
^^^^^^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/ct_svmbir_ppp_bm3d_admm_cg
   examples/ct_svmbir_ppp_bm3d_admm_prox
   examples/deconv_ppp_bm3d_admm
   examples/deconv_ppp_bm3d_apgm
   examples/deconv_ppp_dncnn_admm
   examples/deconv_ppp_dncnn_padmm
   examples/deconv_ppp_bm4d_admm
   examples/demosaic_ppp_bm3d_admm
   examples/superres_ppp_dncnn_admm


Total Variation
^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/ct_abel_tv_admm
   examples/ct_abel_tv_admm_tune
   examples/ct_symcone_tv_padmm
   examples/ct_tv_admm
   examples/ct_multi_tv_admm
   examples/ct_astra_tv_admm
   examples/ct_astra_3d_tv_admm
   examples/ct_astra_3d_approx_tv_box_apgm
   examples/ct_astra_3d_tv_padmm
   examples/ct_3d_tv_padmm
   examples/cl_tv_apgm
   examples/ct_astra_weighted_tv_admm
   examples/ct_tv_consensus_admm
   examples/ct_svmbir_tv_multi
   examples/deconv_circ_tv_admm
   examples/deconv_circ_tv_admm_simple
   examples/deconv_tv_admm
   examples/deconv_tv_admm_tune
   examples/deconv_tv_padmm
   examples/deconv_microscopy_tv_admm
   examples/deconv_microscopy_tv_admm_shard
   examples/deconv_microscopy_allchn_tv_admm
   examples/denoise_l1tv_admm
   examples/denoise_ptv_pdhg
   examples/denoise_tv_admm
   examples/denoise_tv_apgm
   examples/denoise_tv_multi
   examples/denoise_approx_tv_multi
   examples/denoise_cplx_tv_nlpadmm
   examples/denoise_cplx_tv_pdhg
   examples/diffusercam_tv_admm



Sparsity
^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/diffusercam_tv_admm
   examples/sparsecode_nn_admm
   examples/sparsecode_nn_apgm
   examples/sparsecode_conv_admm
   examples/sparsecode_conv_md_admm
   examples/sparsecode_apgm
   examples/sparsecode_poisson_apgm
   examples/video_rpca_admm
   examples/video_rpca_admm_separable


Machine Learning
^^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/ct_datagen_foam2
   examples/ct_modl_train_foam2
   examples/ct_odp_train_foam2
   examples/ct_unet_train_foam2
   examples/deconv_datagen_bsds
   examples/deconv_datagen_foam1
   examples/deconv_modl_train_foam1
   examples/deconv_odp_train_foam1
   examples/denoise_datagen_bsds
   examples/denoise_dncnn_train_bsds
   examples/denoise_dncnn_universal


Organized by Optimization Algorithm
-----------------------------------

.. toctree::
   :maxdepth: 1

ADMM
^^^^

.. toctree::
   :maxdepth: 1

   examples/ct_abel_tv_admm
   examples/ct_abel_tv_admm_tune
   examples/ct_symcone_tv_padmm
   examples/ct_astra_tv_admm
   examples/ct_tv_admm
   examples/ct_astra_3d_tv_admm
   examples/ct_astra_weighted_tv_admm
   examples/ct_multi_tv_admm
   examples/ct_tv_consensus_admm
   examples/ct_svmbir_tv_multi
   examples/ct_svmbir_ppp_bm3d_admm_cg
   examples/ct_svmbir_ppp_bm3d_admm_prox
   examples/deconv_circ_tv_admm
   examples/deconv_circ_tv_admm_simple
   examples/deconv_tv_admm
   examples/deconv_tv_admm_tune
   examples/deconv_microscopy_tv_admm
   examples/deconv_microscopy_tv_admm_shard
   examples/deconv_microscopy_allchn_tv_admm
   examples/deconv_ppp_bm3d_admm
   examples/deconv_ppp_dncnn_admm
   examples/deconv_ppp_bm4d_admm
   examples/diffusercam_tv_admm
   examples/sparsecode_nn_admm
   examples/sparsecode_conv_admm
   examples/sparsecode_conv_md_admm
   examples/demosaic_ppp_bm3d_admm
   examples/superres_ppp_dncnn_admm
   examples/denoise_l1tv_admm
   examples/denoise_tv_admm
   examples/denoise_tv_multi
   examples/denoise_approx_tv_multi
   examples/video_rpca_admm
   examples/video_rpca_admm_separable


Linearized ADMM
^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/ct_svmbir_tv_multi
   examples/denoise_tv_multi


Proximal ADMM
^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/ct_astra_3d_tv_padmm
   examples/ct_3d_tv_padmm
   examples/deconv_tv_padmm
   examples/denoise_tv_multi
   examples/deconv_ppp_dncnn_padmm


Non-linear Proximal ADMM
^^^^^^^^^^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/denoise_cplx_tv_nlpadmm


Consensus ADMM
^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   examples/ct_tv_consensus_admm


PDHG
^^^^

.. toctree::
   :maxdepth: 1

   examples/ct_svmbir_tv_multi
   examples/denoise_ptv_pdhg
   examples/denoise_tv_multi
   examples/denoise_cplx_tv_pdhg


PGM
^^^

.. toctree::
   :maxdepth: 1

   examples/ct_astra_3d_approx_tv_box_apgm
   examples/cl_tv_apgm
   examples/deconv_ppp_bm3d_apgm
   examples/sparsecode_apgm
   examples/sparsecode_nn_apgm
   examples/sparsecode_poisson_apgm
   examples/denoise_tv_apgm
   examples/denoise_approx_tv_multi


PCG
^^^

.. toctree::
   :maxdepth: 1

   examples/ct_astra_noreg_pcg
