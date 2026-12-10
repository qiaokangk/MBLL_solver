"""Response fits for an analytic, signed-flux energy series."""
import numpy as np
import pytest
from mbll.weak_field import ResponseFit, magnetic_response


@pytest.mark.parametrize('even', [True, False])
@pytest.mark.parametrize('sign', [-1, 1])
def test_response_fit(even, sign):
    phi = np.arange(-6, 7)*.02
    e0, linear, quadratic = .7, 0. if even else .31, -1.3
    energy = e0 + linear*phi + quadratic*phi**2
    opened = (np.abs(phi) < .11) & (phi != 0)
    settings = ResponseFit(.1, 2, .04, 4)
    fit, curvature, secant = magnetic_response(phi, energy, opened, sign, even, settings)
    np.testing.assert_allclose(fit[:3], [e0, linear, quadratic], rtol=0, atol=2e-12)
    for response in (curvature, secant):
        np.testing.assert_allclose(response[opened], -2*sign*quadratic, atol=1e-10)
        assert np.isnan(response[~opened]).all()
