# This file is part of multiprofit.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import astropy.table
import numpy as np
import pytest

import lsst.gauss2d.fit as g2f
from lsst.multiprofit.componentconfig import (
    CentroidConfig,
    FluxFractionParameterConfig,
    FluxParameterConfig,
    GaussianComponentConfig,
    ParameterConfig,
    SersicComponentConfig,
    SersicIndexParameterConfig,
)
from lsst.multiprofit.errors import RaDecConversionNotImplementedError
from lsst.multiprofit.fitting.fit_bootstrap_model import (
    CatalogExposurePsfBootstrap,
    CatalogExposureSourcesBootstrap,
    CatalogPsfBootstrapConfig,
    CatalogSourceBootstrapConfig,
    CatalogSourceFitterBootstrap,
    NoisyObservationConfig,
    NoisyPsfObservationConfig,
)
from lsst.multiprofit.fitting.fit_psf import (
    CatalogPsfFitter,
    CatalogPsfFitterConfig,
    CatalogPsfFitterConfigData,
)
from lsst.multiprofit.fitting.fit_source import CatalogSourceFitterConfig, CatalogSourceFitterConfigData
from lsst.multiprofit.modelconfig import ModelConfig
from lsst.multiprofit.modeller import ModelFitConfig, Modeller
from lsst.multiprofit.observationconfig import CoordinateSystemConfig
from lsst.multiprofit.plotting import ErrorValues, plot_catalog_bootstrap, plot_loglike
from lsst.multiprofit.sourceconfig import ComponentGroupConfig, SourceConfig
from lsst.multiprofit.utils import get_params_uniq

shape_img = (23, 27)
reff_x_src, reff_y_src, rho_src, nser_src = 2.5, 3.6, -0.25, 2.0

# TODO: These can be parameterized; should they be?
compute_errors_no_covar = True
compute_errors_from_jacobian = True
include_point_source = False
n_sources = 3
# Set to True for interactive debugging (but don't commit)
plot = False


@pytest.fixture(scope="module")
def channels():
    """Return dict of generic RGB channels."""
    return {band: g2f.Channel.get(band) for band in ("R", "G", "B")}


@pytest.fixture(scope="module")
def config_fitter_psfs(channels) -> dict[g2f.Channel, CatalogExposurePsfBootstrap]:
    """Return dict of bootstrap fitter configs."""
    config_datas = {}
    for idx, (band, channel) in enumerate(channels.items()):
        n_rows = 17 + idx * 2
        n_cols = 15 + idx * 2
        config = CatalogPsfFitterConfig(
            model=SourceConfig(
                component_groups={
                    "": ComponentGroupConfig(
                        centroids={
                            "default": CentroidConfig(
                                x=ParameterConfig(value_initial=n_cols / 2.0),
                                y=ParameterConfig(value_initial=n_rows / 2.0),
                            ),
                        },
                        components_gauss={
                            "gauss1": GaussianComponentConfig(
                                flux=FluxParameterConfig(value_initial=1.0, fixed=True),
                                fluxfrac=FluxFractionParameterConfig(value_initial=0.5, fixed=False),
                                size_x=ParameterConfig(value_initial=1.5 + 0.1 * idx),
                                size_y=ParameterConfig(value_initial=1.7 + 0.13 * idx),
                                rho=ParameterConfig(value_initial=-0.035 - 0.007 * idx),
                            ),
                            "gauss2": GaussianComponentConfig(
                                size_x=ParameterConfig(value_initial=3.1 + 0.24 * idx),
                                size_y=ParameterConfig(value_initial=2.7 + 0.16 * idx),
                                rho=ParameterConfig(value_initial=0.06 + 0.012 * idx),
                                fluxfrac=FluxFractionParameterConfig(value_initial=1.0, fixed=True),
                            ),
                        },
                        is_fractional=True,
                    )
                }
            ),
        )
        config_boot = CatalogPsfBootstrapConfig(
            observation=NoisyPsfObservationConfig(n_rows=n_rows, n_cols=n_cols, gain=1e5),
            n_sources=n_sources,
        )
        config_data = CatalogExposurePsfBootstrap(config=config, config_boot=config_boot)
        config_datas[channel] = config_data

    return config_datas


@pytest.fixture(scope="module")
def config_fitter_source(channels) -> CatalogSourceFitterConfigData:
    """Return dict of bootstrap source fitter configs."""
    config = CatalogSourceFitterConfig(
        config_fit=ModelFitConfig(fit_linear_iter=3),
        config_model=ModelConfig(
            sources={
                "": SourceConfig(
                    component_groups={
                        "": ComponentGroupConfig(
                            components_gauss=(
                                {
                                    "ps": GaussianComponentConfig(
                                        flux=FluxParameterConfig(value_initial=1000),
                                        rho=ParameterConfig(value_initial=0, fixed=True),
                                        size_x=ParameterConfig(value_initial=0, fixed=True),
                                        size_y=ParameterConfig(value_initial=0, fixed=True),
                                    )
                                }
                                if include_point_source
                                else {}
                            ),
                            components_sersic={
                                "ser": SersicComponentConfig(
                                    prior_size_mean=reff_y_src,
                                    prior_size_stddev=1.0,
                                    prior_axrat_mean=reff_x_src / reff_y_src,
                                    prior_axrat_stddev=0.2,
                                    flux=FluxParameterConfig(value_initial=5000),
                                    rho=ParameterConfig(value_initial=rho_src),
                                    size_x=ParameterConfig(value_initial=reff_x_src),
                                    size_y=ParameterConfig(value_initial=reff_y_src),
                                    sersic_index=SersicIndexParameterConfig(fixed=False, value_initial=1.0),
                                ),
                            },
                        )
                    }
                ),
            },
        ),
        convert_cen_xy_to_radec=False,
        compute_errors_no_covar=compute_errors_no_covar,
        compute_errors_from_jacobian=compute_errors_from_jacobian,
    )
    config_data = CatalogSourceFitterConfigData(
        channels=tuple(channels.values()),
        config=config,
    )
    return config_data


@pytest.fixture(scope="module")
def tables_psf_fits(config_fitter_psfs) -> dict[g2f.Channel, astropy.table.Table]:
    """Return fits to bootstrapped PSF."""
    fitter = CatalogPsfFitter()
    fits = {
        channel: fitter.fit(
            catexp=config_fitter_psf,
            config_data=config_fitter_psf,
        )
        for channel, config_fitter_psf in config_fitter_psfs.items()
    }
    return fits


@pytest.fixture(scope="module")
def config_data_sources(
    config_fitter_psfs,
    tables_psf_fits,
) -> dict[g2f.Channel, CatalogExposureSourcesBootstrap]:
    """Return data and configs for bootstrap source fitting."""
    config_datas = {}
    for idx, (channel, config_fitter_psf) in enumerate(config_fitter_psfs.items()):
        table_psf_fits = tables_psf_fits[channel]
        n_rows = shape_img[0] + idx * 2
        n_cols = shape_img[1] + idx * 2
        config_boot = CatalogSourceBootstrapConfig(
            observation=NoisyObservationConfig(
                n_rows=n_rows,
                n_cols=n_cols,
                band=channel.name,
                background=100,
                coordsys=CoordinateSystemConfig(x_min=-2 + 3 * idx, y_min=5 - 4 * idx),
            ),
            n_sources=n_sources,
        )
        config_data = CatalogExposureSourcesBootstrap(
            config_boot=config_boot,
            table_psf_fits=table_psf_fits,
        )
        config_datas[channel] = config_data

    return config_datas


def test_fit_psf(config_fitter_psfs, tables_psf_fits):
    """Check that the bootstrap PSF fits are sensible."""
    for band, results in tables_psf_fits.items():
        assert len(results) == n_sources
        assert np.sum(results["mpf_psf_unknown_flag"]) == 0
        assert all(np.isfinite(list(results[0].values())))
        config_data_psf = config_fitter_psfs[band]
        psf_model_init = config_data_psf.config.make_psf_model()
        psfdata = CatalogPsfFitterConfigData(config=config_data_psf.config)
        psf_model_fit = psfdata.psf_model
        psfdata.init_psf_model(results[0])
        assert len(psf_model_init.components) == len(psf_model_fit.components)
        params_init = psf_model_init.parameters()
        params_fit = psf_model_fit.parameters()
        assert len(params_init) == len(params_fit)
        for p_init, p_meas in zip(params_init, params_fit):
            assert p_meas.fixed == p_init.fixed
            if p_meas.fixed:
                assert p_init.value == p_meas.value
            else:
                value = p_meas.value
                # TODO: come up with better (noise-dependent) thresholds here
                if isinstance(p_init, g2f.IntegralParameterD):
                    atol, rtol = 0, 0.02
                elif isinstance(p_init, g2f.ProperFractionParameterD):
                    atol, rtol = 0.1, 0.01
                elif isinstance(p_init, g2f.RhoParameterD):
                    atol, rtol = 0.05, 0.1
                elif isinstance(p_init, g2f.SigmaXParameterD) or isinstance(p_init, g2f.SigmaYParameterD):
                    atol, rtol = 0.01, 0.1
                else:
                    atol, rtol = 0.01, 0.1
                assert np.isclose(p_init.value, value, atol=atol, rtol=rtol)


def test_fit_psf_shape():
    """Test that the PSF table has the size and shape of the PSF itself,
    whatever the smallest size that the fit allows.
    """
    sigma_x, sigma_y, rho = 2.0, 1.6, 0.3
    results = {}
    for sigma_min in (0.8, 1.2):
        config = CatalogPsfFitterConfig(
            model=SourceConfig(
                component_groups={
                    "": ComponentGroupConfig(
                        centroids={
                            "default": CentroidConfig(
                                x=ParameterConfig(value_initial=12.5), y=ParameterConfig(value_initial=12.5)
                            ),
                        },
                        components_gauss={
                            "gauss": GaussianComponentConfig(
                                flux=FluxParameterConfig(value_initial=1.0, fixed=True),
                                size_x=ParameterConfig(value_initial=sigma_x),
                                size_y=ParameterConfig(value_initial=sigma_y),
                                rho=ParameterConfig(value_initial=rho),
                            ),
                        },
                    )
                }
            ),
            sigma_min=sigma_min,
        )
        config_boot = CatalogPsfBootstrapConfig(
            observation=NoisyPsfObservationConfig(n_rows=25, n_cols=25, gain=1e8), n_sources=1
        )
        catexp = CatalogExposurePsfBootstrap(config=config, config_boot=config_boot)
        results[sigma_min] = CatalogPsfFitter().fit(catexp=catexp, config_data=catexp)[0]
    for sigma_min, row in results.items():
        assert np.isclose(row["mpf_psf_gauss_sigma_x"], sigma_x, rtol=1e-3), sigma_min
        assert np.isclose(row["mpf_psf_gauss_sigma_y"], sigma_y, rtol=1e-3), sigma_min
        assert np.isclose(row["mpf_psf_gauss_rho"], rho, atol=1e-3), sigma_min


def test_fit_source(config_fitter_source, config_data_sources):
    """Test bootstrap source fitting."""
    fitter = CatalogSourceFitterBootstrap()
    # We don't have or need a multiband input catalog - just use the first one
    catalog_multi = next(iter(config_data_sources.values())).get_catalog()
    catexps = list(config_data_sources.values())

    defer_conversion = config_fitter_source.config.defer_radec_conversion
    config_fitter_source.config.convert_cen_xy_to_radec = True

    conversion_error_cls = RaDecConversionNotImplementedError
    conversion_error_key = conversion_error_cls.column_name()
    fitter.errors_expected[conversion_error_cls] = conversion_error_key
    config_fitter_source.config.flag_errors[conversion_error_key] = conversion_error_cls.__name__

    # Test both code paths for failure to convert RA/Dec, returning to original
    for value in (not defer_conversion, defer_conversion):
        config_fitter_source.config.defer_radec_conversion = value
        results = fitter.fit(catalog_multi=catalog_multi, catexps=catexps, config_data=config_fitter_source)
        assert np.all(results[f"mpf_{conversion_error_key}"] == 1)

    config_fitter_source.config.convert_cen_xy_to_radec = False
    results = fitter.fit(catalog_multi=catalog_multi, catexps=catexps, config_data=config_fitter_source)
    assert len(results) == n_sources
    assert np.sum(results["mpf_unknown_flag"]) == 0
    assert all(np.isfinite(list(results[0].values())))

    model = fitter.get_model(
        0,
        catalog_multi=catalog_multi,
        catexps=catexps,
        config_data=config_fitter_source,
        results=results,
    )

    model_sources, priors = config_fitter_source.config.make_sources(
        channels=list(config_data_sources.keys())
    )
    model_true = g2f.ModelD(data=model.data, psfmodels=model.psfmodels, sources=model_sources)
    fitter.initialize_model(model_true, catalog_multi[0], catexps=catexps)
    params_true = tuple(param.value for param in get_params_uniq(model_true, fixed=False))
    plot_catalog_bootstrap(
        results, histtype="step", paramvals_ref=params_true, plot_total_fluxes=True, plot_colors=True
    )
    if plot:
        import matplotlib.pyplot as plt

        plt.show()

    variances = []
    for return_negative in (False, True):
        variances.append(
            fitter.modeller.compute_variances(
                model,
                transformed=False,
                options=g2f.HessianOptions(return_negative=return_negative),
                use_diag_only=True,
            )
        )
        assert np.all(variances[-1] > 0)
        if return_negative:
            variances = np.array(variances)
            variances[variances <= 0] = 0
            variances = list(variances)

    # Bootstrap errors
    model.setup_evaluators(evaluatormode=g2f.EvaluatorMode.image)
    model.evaluate()
    img_data_old = []
    for obs, output in zip(model.data, model.outputs):
        img_data_old.append(obs.image.data.copy())
        img = obs.image.data
        img.flat = output.data.flat
    options_hessian = g2f.HessianOptions(return_negative=return_negative)
    variances_bootstrap = fitter.modeller.compute_variances(model, transformed=False, options=options_hessian)
    variances_bootstrap_diag = fitter.modeller.compute_variances(
        model, transformed=False, options=options_hessian, use_diag_only=True
    )
    for obs, img_datum_old in zip(model.data, img_data_old):
        obs.image.data.flat = img_datum_old.flat
    variances_jac = fitter.modeller.compute_variances(model, transformed=False)
    variances_jac_diag = fitter.modeller.compute_variances(model, transformed=False, use_diag_only=True)

    errors_plot = {
        "inv_hess": ErrorValues(values=np.sqrt(variances[0]), kwargs_plot={"linestyle": "-", "color": "r"}),
        "-inv_hess": ErrorValues(values=np.sqrt(variances[1]), kwargs_plot={"linestyle": "--", "color": "r"}),
        "inv_jac": ErrorValues(values=np.sqrt(variances_jac), kwargs_plot={"linestyle": "-.", "color": "r"}),
        "boot_hess": ErrorValues(
            values=np.sqrt(variances_bootstrap), kwargs_plot={"linestyle": "-", "color": "b"}
        ),
        "boot_diag": ErrorValues(
            values=np.sqrt(variances_bootstrap_diag), kwargs_plot={"linestyle": "--", "color": "b"}
        ),
        "boot_jac_diag": ErrorValues(
            values=np.sqrt(variances_jac_diag), kwargs_plot={"linestyle": "-.", "color": "m"}
        ),
    }
    fig, ax = plot_loglike(model, errors=errors_plot, values_reference=params_true)
    if plot:
        plt.tight_layout()
        plt.show()


def fit_errors(config_fitter_source, config_data_sources, modeller=None, **kwargs):
    """Fit all sources, and return the values and errors of the parameters."""
    config = CatalogSourceFitterConfig(
        config_fit=config_fitter_source.config.config_fit,
        config_model=config_fitter_source.config.config_model,
        convert_cen_xy_to_radec=False,
        **kwargs,
    )
    fitter = CatalogSourceFitterBootstrap(**({} if modeller is None else {"modeller": modeller}))
    results = fitter.fit(
        catalog_multi=next(iter(config_data_sources.values())).get_catalog(),
        catexps=list(config_data_sources.values()),
        config_data=CatalogSourceFitterConfigData(channels=config_fitter_source.channels, config=config),
    )
    assert np.sum(results["mpf_unknown_flag"]) == 0
    columns = [column for column in results.colnames if f"{column}_err" in results.colnames]
    assert len(columns) > 5
    return tuple(
        np.array([results[f"{column}{suffix}"] for column in columns], dtype=float) for suffix in ("", "_err")
    )


class ModellerNegativeVariance(Modeller):
    """A modeller whose variances from the Jacobian have an invalid value."""

    @staticmethod
    def compute_variances(model, **kwargs):
        variances = np.array(Modeller.compute_variances(model, **kwargs))
        if "options" not in kwargs:
            variances[2] = -1
        return variances


@pytest.mark.parametrize("no_covar", [False, True])
def test_errors_fallback(config_fitter_source, config_data_sources, no_covar):
    """Test that the Hessian is used if the Jacobian gives no valid error."""
    kwargs = {"compute_errors_no_covar": no_covar}
    values, errors = fit_errors(config_fitter_source, config_data_sources, **kwargs)
    values_fallback, errors_fallback = fit_errors(
        config_fitter_source, config_data_sources, modeller=ModellerNegativeVariance(), **kwargs
    )
    np.testing.assert_array_equal(values, values_fallback)
    assert np.isfinite(errors).all()
    # The errors from the Hessian do not have the priors
    np.testing.assert_allclose(errors_fallback, errors, rtol=0.5)


def test_errors_covariances(config_fitter_source, config_data_sources):
    """Test that the errors have the covariances by default."""
    _, errors = fit_errors(config_fitter_source, config_data_sources)
    _, errors_covar = fit_errors(config_fitter_source, config_data_sources, compute_errors_no_covar=False)
    _, errors_no_covar = fit_errors(config_fitter_source, config_data_sources, compute_errors_no_covar=True)
    np.testing.assert_array_equal(errors, errors_covar)
    ratio = errors_covar / errors_no_covar
    assert (ratio > 1 - 1e-6).all()
    assert (np.max(ratio, axis=0) > 1.1).all()


class CatalogSourceFitterRaDec(CatalogSourceFitterBootstrap):
    """A bootstrap fitter with a simple conversion to sky coordinates."""

    def get_model_radec(self, source, cen_x, cen_y):
        return cen_x / 3600.0, cen_y / 3600.0


@pytest.mark.parametrize("backgrounds", [(3e4, 10, 10), (10, 10, 3e4)])
def test_fit_psmodel_final(channels, tables_psf_fits, backgrounds):
    """Test the likelihood difference between the fit and a point source."""
    bands = tuple(channels.values())
    # One of the bands is so noisy that it says little about the size, and the
    # result must not depend on its place.
    delta_lnls = {}
    for size in (1e-3, 2.0):
        config_data = CatalogSourceFitterConfigData(
            channels=bands,
            config=CatalogSourceFitterConfig(
                config_fit=ModelFitConfig(fit_linear_iter=3),
                config_model=ModelConfig(
                    sources={
                        "": SourceConfig(
                            component_groups={
                                "": ComponentGroupConfig(
                                    components_gauss={
                                        "gauss": GaussianComponentConfig(
                                            flux=FluxParameterConfig(value_initial=5000),
                                            rho=ParameterConfig(value_initial=0, fixed=True),
                                            size_x=ParameterConfig(value_initial=size, fixed=True),
                                            size_y=ParameterConfig(value_initial=size, fixed=True),
                                        )
                                    },
                                )
                            }
                        ),
                    },
                ),
                centroid_pixel_offset=-0.5,
                fit_psmodel_final=True,
            ),
        )
        catexps = [
            CatalogExposureSourcesBootstrap(
                config_boot=CatalogSourceBootstrapConfig(
                    observation=NoisyObservationConfig(
                        n_rows=shape_img[0], n_cols=shape_img[1], band=channel.name, background=background
                    ),
                    n_sources=n_sources,
                ),
                table_psf_fits=tables_psf_fits[channel],
            )
            for channel, background in zip(bands, backgrounds)
        ]
        results = CatalogSourceFitterRaDec().fit(
            catalog_multi=catexps[0].get_catalog(), catexps=catexps, config_data=config_data
        )
        assert np.sum(results["mpf_unknown_flag"]) == 0
        delta_lnls[size] = results["mpf_delta_lnL_fit_ps"]
    # A tiny source is a point source, up to the tolerance of the fit.
    assert np.all(np.abs(delta_lnls[1e-3]) < 1)
    assert np.all(delta_lnls[2.0] > 50)
