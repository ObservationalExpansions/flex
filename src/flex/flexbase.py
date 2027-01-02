from numbers import Integral, Real

import numpy as np

# for the Laguerre polynomials
from scipy.special import eval_genlaguerre


def _as_1d_numeric_array(name, value):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array-like structure.") from exc

    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array-like structure.")

    return array


def _as_scalar_or_matching_array(name, value, shape):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a scalar or array-like structure.")

    if isinstance(value, Real):
        return value

    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a scalar or numeric array-like structure.") from exc

    if array.ndim == 0:
        return array.item()
    if array.shape != shape:
        raise ValueError(f"{name} must be scalar or have the same shape as R.")

    return array


class FLEX:
    """
   FLEX class for calculating Laguerre basis amplitudes.

    This class provides methods for calculating Laguerre basis amplitudes based on Weinberg & Petersen (2021).

    Parameters:
        rscl (float): Scale parameter for the Laguerre basis.
        mass (array-like): Mass values for particles.
        phi (array-like): Angular phi values.
        velocity (array-like): Velocity values.
        R (array-like): Radial values.
        mmax (int): Maximum order parameter for m.
        nmax (int): Maximum order parameter for n.

    Methods:
        gamma_n(nrange, rscl): Calculate the Laguerre alpha=1 normalisation.
        G_n(R, nrange, rscl): Calculate the Laguerre basis.
        n_m(): Calculate the angular normalisation.
        laguerre_amplitudes(): Calculate Laguerre amplitudes for the given parameters.
        laguerre_covariance(): Calculate covariance across Laguerre orders.
        laguerre_reconstruction(rr, pp): Calculate Laguerre reconstruction.

    Attributes:
        rscl (float): Scale parameter for the Laguerre basis.
        mass (array-like): Mass values for particles.
        phi (array-like): Angular phi values.
        velocity (array-like): Velocity values.
        R (array-like): Radial values.
        mmax (int): Maximum order parameter for m.
        nmax (int): Maximum order parameter for n.
        coscoefs (array-like): Cosine coefficients.
        sincoefs (array-like): Sine coefficients.
        coscovariance (array-like): Covariance across cosine Laguerre orders.
        sincovariance (array-like): Covariance across sine Laguerre orders.
        reconstruction (array-like): Laguerre reconstruction result.
    """

    def __init__(self, rscl, mmax, nmax, R, phi, mass=1., velocity=1., newaxis=False,
                 chunk_size=65536):
        """
        Initialize the LaguerreAmplitudes instance with parameters.

        Args:
            rscl (float): Scale parameter for the Laguerre basis.
            mmax (int): Maximum Fourier harmonic order.
            nmax (int): Maximum Laguerre order.
            R (array-like): Radial values.
            velocity (array-like): Velocity values.
            mass (integer or array-like): Mass values for particles.
            phi (integer or array-like): Angular phi values.

        """

        # check for input validity
        if not isinstance(rscl, Real) or isinstance(rscl, bool):
            raise ValueError("rscl must be a scalar value.")
        if not isinstance(mmax, Integral) or isinstance(mmax, bool) or mmax < 0:
            raise ValueError("mmax must be a non-negative integer.")
        if not isinstance(nmax, Integral) or isinstance(nmax, bool) or nmax < 0:
            raise ValueError("nmax must be a non-negative integer.")
        if not isinstance(chunk_size, Integral) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer.")
        if not isinstance(R, (np.ndarray, list, tuple)):
            raise ValueError("R must be an array-like structure.")
        if not isinstance(phi, (np.ndarray, list, tuple)):
            raise ValueError("phi must be an array-like structure.")
        if not isinstance(mass, (Real, np.ndarray, list, tuple)):
            raise ValueError("mass must be a scalar or array-like structure.")
        if not isinstance(velocity, (Real, np.ndarray, list, tuple)):
            raise ValueError("velocity must be a scalar or array-like structure.")

        R = _as_1d_numeric_array("R", R)
        phi = _as_1d_numeric_array("phi", phi)
        if phi.shape != R.shape:
            raise ValueError("phi must have the same shape as R.")

        mass = _as_scalar_or_matching_array("mass", mass, R.shape)
        velocity = _as_scalar_or_matching_array("velocity", velocity, R.shape)

        self.rscl     = rscl
        self.mmax     = mmax
        self.nmax     = nmax
        self.R        = R
        self.phi      = phi
        self.mass     = mass
        self.velocity = velocity
        self.chunk_size = int(chunk_size)

        # run the amplitude calculation
        if newaxis:
            self.laguerre_amplitudes_newaxis()
        else:
            # default behaviour 
            self.laguerre_amplitudes()

    def _gamma_n(self, nrange, rscl):
        """
        Calculate the Laguerre alpha=1 normalisation.

        Args:
            nrange (array-like): Range of order parameters.
            rscl (float): Scale parameter for the Laguerre basis.

        Returns:
            array-like: Laguerre alpha=1 normalisation values.
        """
        return (rscl / 2.) * np.sqrt(nrange + 1.)

    def _G_n(self, R, nrange, rscl):
        """
        Calculate the Laguerre basis.

        Args:
            R (array-like): Radial values.
            nrange (array-like): Range of order parameters.
            rscl (float): Scale parameter for the Laguerre basis.

        Returns:
            array-like: Laguerre basis values.
        """
        laguerrevalues = np.array([eval_genlaguerre(n, 1, 2 * R / rscl)/self._gamma_n(n, rscl) for n in nrange])
        return np.exp(-R / rscl) * laguerrevalues

    def _n_m(self):
        """
        Calculate the angular normalisation.

        Returns:
            array-like: Angular normalisation values.
        """
        deltam0 = np.zeros(self.mmax+1)

        deltam0[0] = 1.0

        return np.power((deltam0 + 1) * np.pi / 2.,-1.)

    def laguerre_amplitudes_newaxis(self):
        """
        Calculate Laguerre amplitudes for the given parameters.

        Returns:
            tuple: Tuple containing the cosine and sine amplitudes.
        """

        self._calculate_amplitudes()


    def laguerre_amplitudes(self):
        """
        Calculate Laguerre amplitudes for the given parameters.

        Returns:
            none. Attributes are added containing the cosine and sine amplitudes.
        """

        self._calculate_amplitudes()

    def _calculate_amplitudes(self):
        """Accumulate coefficients in bounded blocks, skipping invalid samples."""
        mrange = np.arange(self.mmax + 1)
        nrange = np.arange(self.nmax)
        nmvals = self._n_m()
        coscoefs = np.zeros((self.mmax + 1, self.nmax))
        sincoefs = np.zeros_like(coscoefs)

        for start in range(0, self.R.size, self.chunk_size):
            stop = min(start + self.chunk_size, self.R.size)
            radial = self._G_n(self.R[start:stop], nrange, self.rscl)
            angles = self.phi[start:stop]
            mass = self.mass if np.isscalar(self.mass) else self.mass[start:stop]
            velocity = self.velocity if np.isscalar(self.velocity) else self.velocity[start:stop]
            weights = mass * velocity
            weights = np.broadcast_to(weights, (stop - start,))
            valid = (
                np.isfinite(angles)
                & np.isfinite(weights)
                & np.all(np.isfinite(radial), axis=0)
            )
            if not np.any(valid):
                continue

            angles = angles[valid]
            weights = weights[valid]
            radial = radial[:, valid]
            cosm = nmvals[:, None] * np.cos(mrange[:, None] * angles)
            sinm = nmvals[:, None] * np.sin(mrange[:, None] * angles)
            coscoefs += np.einsum('mk,nk,k->mn', cosm, radial, weights)
            sincoefs += np.einsum('mk,nk,k->mn', sinm, radial, weights)

        self.coscoefs = coscoefs
        self.sincoefs = sincoefs

    def laguerre_covariance(self):
        """Calculate covariance across Laguerre orders for each harmonic.

        Each finite particle is treated as one observation. Particles with a
        non-finite radius, angle, mass, velocity, or basis value are skipped.
        Cosine and sine terms are handled separately.

        Returns:
            tuple: The cosine and sine unbiased sample covariance arrays. Both
            have axes ordered as ``(m, n, n)``.

        Raises:
            ValueError: If fewer than two finite particles are available.
        """
        if self.R.size < 2:
            raise ValueError("At least two particles are required to calculate covariance.")

        nmvals = self._n_m()
        mrange = np.arange(self.mmax + 1)
        nrange = np.arange(self.nmax)
        cos_sum = np.zeros((self.mmax + 1, self.nmax))
        sin_sum = np.zeros_like(cos_sum)
        cos_products = np.zeros((self.mmax + 1, self.nmax, self.nmax))
        sin_products = np.zeros_like(cos_products)
        count = 0

        for start in range(0, self.R.size, self.chunk_size):
            stop = min(start + self.chunk_size, self.R.size)
            radial = self._G_n(self.R[start:stop], nrange, self.rscl)
            angles = self.phi[start:stop]
            weights = self.mass if np.isscalar(self.mass) else self.mass[start:stop]
            velocity = self.velocity if np.isscalar(self.velocity) else self.velocity[start:stop]
            weights = weights * velocity
            weights = np.broadcast_to(weights, (stop - start,))
            valid = (
                np.isfinite(self.R[start:stop])
                & np.isfinite(angles)
                & np.isfinite(weights)
                & np.all(np.isfinite(radial), axis=0)
            )
            if not np.any(valid):
                continue

            angles = angles[valid]
            weights = weights[valid]
            radial = radial[:, valid]
            count += angles.size
            cosm = nmvals[:, None] * np.cos(mrange[:, None] * angles)
            sinm = nmvals[:, None] * np.sin(mrange[:, None] * angles)
            cos_terms = cosm[:, None, :] * radial[None, :, :] * weights
            sin_terms = sinm[:, None, :] * radial[None, :, :] * weights
            cos_sum += np.sum(cos_terms, axis=2)
            sin_sum += np.sum(sin_terms, axis=2)
            cos_products += np.einsum('mni,mji->mnj', cos_terms, cos_terms)
            sin_products += np.einsum('mni,mji->mnj', sin_terms, sin_terms)

        if count < 2:
            raise ValueError("At least two finite particles are required to calculate covariance.")
        self.coscovariance = (
            cos_products - np.einsum('mn,mj->mnj', cos_sum, cos_sum) / count
        ) / (count - 1)
        self.sincovariance = (
            sin_products - np.einsum('mn,mj->mnj', sin_sum, sin_sum) / count
        ) / (count - 1)
        return self.coscovariance, self.sincovariance

    def laguerre_reconstruction(self, rr, pp):
        """
        Reconstruct a function using Laguerre amplitudes.

        Args:
            rr (array-like): Radial values.
            pp (array-like): Angular phi values.

        This method reconstructs a function using the Laguerre amplitudes calculated with the `laguerre_amplitudes` method.

        Returns:
            array-like: The reconstructed function values.
        """
        rr = _as_1d_numeric_array("rr", rr)
        pp = _as_1d_numeric_array("pp", pp)
        if pp.shape != rr.shape:
            raise ValueError("pp must have the same shape as rr.")

        mrange = np.arange(0, self.mmax + 1, 1)
        reconstruction = np.empty(rr.size)
        nrange = np.arange(self.nmax)
        for start in range(0, rr.size, self.chunk_size):
            stop = min(start + self.chunk_size, rr.size)
            radial = self._G_n(rr[start:stop], nrange, self.rscl)
            angles = pp[start:stop]
            cosm = np.cos(mrange[:, None] * angles)
            sinm = np.sin(mrange[:, None] * angles)
            cos_reconstruction = np.einsum('mn,mk,nk->k', self.coscoefs, cosm, radial)
            sin_reconstruction = np.einsum('mn,mk,nk->k', self.sincoefs, sinm, radial)
            reconstruction[start:stop] = 0.5 * (cos_reconstruction + sin_reconstruction)

        self.reconstruction = reconstruction
