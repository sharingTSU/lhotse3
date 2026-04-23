from dataclasses import dataclass, field
from typing import Optional, Tuple, Union

import numpy as np
import torch

from lhotse.augmentation.transform import AudioTransform
from lhotse.utils import Seconds, is_module_available


@dataclass
class NoiseReduction(AudioTransform):
    """
    Noise reduction using noisereduce library (based on spectral gating).
    See: https://github.com/timsainb/noisereduce
    """

    stationary: bool = False
    prop_decrease: float = 1.0
    time_constant_s: float = 2.0
    freq_mask_smooth_hz: float = 500.0
    time_mask_smooth_ms: float = 50.0
    thresh_n_mult_nonstationary: int = 2
    sigmoid_slope_nonstationary: float = 10.0
    n_fft: int = 1024
    win_length: Optional[int] = None
    hop_length: Optional[int] = None
    n_std_thresh_stationary: float = 1.5
    clip_noise_stationary: bool = True
    use_tqdm: bool = False
    n_jobs: int = 1

    def __call__(
        self, samples: Union[np.ndarray, torch.Tensor], sampling_rate: int
    ) -> np.ndarray:
        if torch.is_tensor(samples):
            samples = samples.cpu().numpy()

        augmented = reduce_noise(
            samples,
            sampling_rate=sampling_rate,
            stationary=self.stationary,
            prop_decrease=self.prop_decrease,
            time_constant_s=self.time_constant_s,
            freq_mask_smooth_hz=self.freq_mask_smooth_hz,
            time_mask_smooth_ms=self.time_mask_smooth_ms,
            thresh_n_mult_nonstationary=self.thresh_n_mult_nonstationary,
            sigmoid_slope_nonstationary=self.sigmoid_slope_nonstationary,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_std_thresh_stationary=self.n_std_thresh_stationary,
            clip_noise_stationary=self.clip_noise_stationary,
            use_tqdm=self.use_tqdm,
            n_jobs=self.n_jobs,
        )
        return augmented

    def reverse_timestamps(
        self, offset: Seconds, duration: Optional[Seconds], sampling_rate: int
    ) -> Tuple[Seconds, Optional[Seconds]]:
        return offset, duration


def reduce_noise(
    audio: np.ndarray,
    sampling_rate: int = 16000,
    stationary: bool = False,
    prop_decrease: float = 1.0,
    time_constant_s: float = 2.0,
    freq_mask_smooth_hz: float = 500.0,
    time_mask_smooth_ms: float = 50.0,
    thresh_n_mult_nonstationary: int = 2,
    sigmoid_slope_nonstationary: float = 10.0,
    n_fft: int = 1024,
    win_length: Optional[int] = None,
    hop_length: Optional[int] = None,
    n_std_thresh_stationary: float = 1.5,
    clip_noise_stationary: bool = True,
    use_tqdm: bool = False,
    n_jobs: int = 1,
) -> np.ndarray:
    """
    Applies noise reduction using noisereduce library.

    :param audio: the input audio, expected to be 2D with shape (channels, samples).
    :param sampling_rate: the sampling rate of the audio.
    :param stationary: If True, use stationary noise reduction (spectral gating).
        If False, use non-stationary noise reduction.
    :param prop_decrease: Proportion of noise to decrease. 1.0 means all noise,
        0.0 means no noise reduction.
    :param time_constant_s: Time constant for non-stationary noise estimation (in seconds).
    :param freq_mask_smooth_hz: Frequency smoothing for mask (in Hz).
    :param time_mask_smooth_ms: Time smoothing for mask (in milliseconds).
    :param thresh_n_mult_nonstationary: Threshold multiplier for non-stationary noise.
    :param sigmoid_slope_nonstationary: Sigmoid slope for non-stationary noise.
    :param n_fft: FFT window size.
    :param win_length: Window length. If None, defaults to n_fft.
    :param hop_length: Hop length. If None, defaults to n_fft // 4.
    :param n_std_thresh_stationary: Number of standard deviations above mean to threshold
        for stationary noise.
    :param clip_noise_stationary: If True, clip the noise estimate for stationary noise.
    :param use_tqdm: If True, show progress bar.
    :param n_jobs: Number of parallel jobs for multi-channel audio.
    :return: the noise-reduced audio.
    """
    if not is_module_available("noisereduce"):
        raise ImportError(
            "Please install noisereduce first using 'pip install noisereduce'"
        )

    import noisereduce as nr

    assert audio.ndim == 2, f"Expected 2D audio shape, got: {audio.shape}"

    dtype = audio.dtype
    num_channels, num_samples = audio.shape

    nr_kwargs = {
        "sampling_rate": sampling_rate,
        "stationary": stationary,
        "prop_decrease": prop_decrease,
        "time_constant_s": time_constant_s,
        "freq_mask_smooth_hz": freq_mask_smooth_hz,
        "time_mask_smooth_ms": time_mask_smooth_ms,
        "thresh_n_mult_nonstationary": thresh_n_mult_nonstationary,
        "sigmoid_slope_nonstationary": sigmoid_slope_nonstationary,
        "n_fft": n_fft,
        "win_length": win_length,
        "hop_length": hop_length,
        "n_std_thresh_stationary": n_std_thresh_stationary,
        "clip_noise_stationary": clip_noise_stationary,
        "use_tqdm": use_tqdm,
        "n_jobs": n_jobs,
    }

    if num_channels == 1:
        reduced = nr.reduce_noise(y=audio[0], **nr_kwargs)
        reduced = reduced.reshape(1, -1)
    else:
        reduced = nr.reduce_noise(y=audio, **nr_kwargs)

    if reduced.shape[1] != num_samples:
        if reduced.shape[1] > num_samples:
            reduced = reduced[:, :num_samples]
        else:
            reduced = np.pad(
                reduced, ((0, 0), (0, num_samples - reduced.shape[1])), mode="constant"
            )

    return reduced.astype(dtype)
