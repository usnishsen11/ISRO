# -*- coding: utf-8 -*-
"""
Created on Mon Jul 21 21:50:04 2025

@author: Usnish Sen
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve


df = pd.read_csv(r'D:\Orbiting Carbon Observatory-2(SAC)\spectral degradation\spectrum.csv', header=None)
df.columns = ["Wavelength", "Radiance"]

wavelength = df["Wavelength"].values
radiance = df["Radiance"].values


def degrade_spectrum(wavelength, radiance, fwhm):
    dw = np.mean(np.diff(wavelength))
    #dw=0.02
    #sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    sigma = fwhm/2.35
    kernel_width = int(6 * sigma / dw)
    x = np.linspace(-kernel_width * dw, kernel_width * dw, 2 * kernel_width + 1)
    gaussian_kernel = np.exp(-0.5 * (x / sigma)**2)
    gaussian_kernel /= gaussian_kernel.sum()
    degraded_radiance = fftconvolve(radiance, gaussian_kernel, mode='same')
    return degraded_radiance

fwhm = 0.5
degraded = degrade_spectrum(wavelength, radiance, fwhm)

plt.figure(figsize=(10, 5))
plt.plot(wavelength, radiance, label="Original Spectrum", alpha=0.6, color='black')
plt.plot(wavelength, degraded, label=f"Degraded Spectrum (FWHM = {fwhm} nm)", color='red')
plt.xlabel("Wavelength (nm)")
plt.ylabel("Radiance")
plt.title("Spectral Degradation using Gaussian Convolution")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(r'D:\Orbiting Carbon Observatory-2(SAC)\spectral degradation\degraded_spectrum.png',dpi=300)
plt.show()

'''output_df = pd.DataFrame({
    "Wavelength": wavelength,
    "Degraded_Radiance": degraded
})
output_df.to_csv("degraded_spectrum.csv", index=False)
'''