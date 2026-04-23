import logging
from pathlib import Path
from typing import List, Optional

import click
from tqdm import tqdm

from lhotse import RecordingSet
from lhotse.audio.backend import save_audio

SUPPORTED_EXTENSIONS = [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".sph"]


def load_recordings_from_dir(
    input_path: Path,
    extensions: List[str],
    num_jobs: int,
    verbose: bool,
) -> RecordingSet:
    all_recordings = []
    seen_ids = set()

    for ext in extensions:
        pattern = f"*{ext}"
        if verbose:
            logging.info(f"Scanning for {pattern} files...")
        try:
            recordings = RecordingSet.from_dir(
                path=input_path,
                pattern=pattern,
                num_jobs=num_jobs,
            )
            for rec in recordings:
                if rec.id not in seen_ids:
                    seen_ids.add(rec.id)
                    all_recordings.append(rec)
        except Exception as e:
            if verbose:
                logging.warning(f"Failed to scan for {pattern}: {e}")
            continue

    return RecordingSet.from_recordings(all_recordings)


@click.command()
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("output_dir", type=click.Path(file_okay=False))
@click.option(
    "--extensions",
    "-e",
    type=str,
    default=",".join(SUPPORTED_EXTENSIONS),
    help=f"Comma-separated list of audio extensions to process (default: {','.join(SUPPORTED_EXTENSIONS)})",
)
@click.option(
    "--pattern",
    "-p",
    type=str,
    default=None,
    help="Glob pattern for audio files (e.g., '*.wav'). If specified, overrides --extensions.",
)
@click.option(
    "--num-jobs",
    "-j",
    type=int,
    default=1,
    help="Number of parallel jobs for scanning audio files (default: 1)",
)
@click.option(
    "--stationary",
    is_flag=True,
    help="Use stationary noise reduction (spectral gating) instead of non-stationary",
)
@click.option(
    "--prop-decrease",
    type=float,
    default=1.0,
    help="Proportion of noise to decrease (0.0 to 1.0, default: 1.0)",
)
@click.option(
    "--time-constant-s",
    type=float,
    default=2.0,
    help="Time constant for non-stationary noise estimation in seconds (default: 2.0)",
)
@click.option(
    "--freq-mask-smooth-hz",
    type=float,
    default=500.0,
    help="Frequency smoothing for mask in Hz (default: 500.0)",
)
@click.option(
    "--time-mask-smooth-ms",
    type=float,
    default=50.0,
    help="Time smoothing for mask in milliseconds (default: 50.0)",
)
@click.option(
    "--n-fft",
    type=int,
    default=1024,
    help="FFT window size (default: 1024)",
)
@click.option(
    "--output-format",
    "-f",
    type=str,
    default="wav",
    help="Output audio format (default: wav, supports: wav, flac, mp3, ogg)",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Enable verbose logging",
)
def denoise(
    input_dir: str,
    output_dir: str,
    extensions: str,
    pattern: Optional[str],
    num_jobs: int,
    stationary: bool,
    prop_decrease: float,
    time_constant_s: float,
    freq_mask_smooth_hz: float,
    time_mask_smooth_ms: float,
    n_fft: int,
    output_format: str,
    verbose: bool,
):
    """
    Denoise audio files in INPUT_DIR using noisereduce library and save to OUTPUT_DIR.

    Supports WAV, MP3, FLAC, OGG, M4A, and SPH formats by default.

    Example usage:

        lhotse denoise ./input_audio ./output_denoised

        lhotse denoise ./input ./output -e ".wav,.mp3" -j 4 --stationary

        lhotse denoise ./input ./output -p "*.wav" --verbose
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logging.info(f"Scanning audio files in: {input_path}")

    try:
        if pattern is not None:
            logging.info(f"Using pattern: {pattern}")
            recordings = RecordingSet.from_dir(
                path=input_path,
                pattern=pattern,
                num_jobs=num_jobs,
            )
        else:
            ext_list = [e.strip() for e in extensions.split(",") if e.strip()]
            if not ext_list:
                ext_list = SUPPORTED_EXTENSIONS
            logging.info(f"Using extensions: {', '.join(ext_list)}")
            recordings = load_recordings_from_dir(
                input_path=input_path,
                extensions=ext_list,
                num_jobs=num_jobs,
                verbose=verbose,
            )
    except Exception as e:
        logging.error(f"Failed to load audio files: {e}")
        if verbose:
            import traceback

            traceback.print_exc()
        return

    if len(recordings) == 0:
        if pattern:
            msg = f"No audio files found in {input_path} matching pattern {pattern}"
        else:
            msg = f"No audio files found in {input_path} with extensions: {extensions}"
        logging.warning(msg)
        return

    logging.info(f"Found {len(recordings)} audio files")

    recordings_denoised = recordings.denoise(
        stationary=stationary,
        prop_decrease=prop_decrease,
        time_constant_s=time_constant_s,
        freq_mask_smooth_hz=freq_mask_smooth_hz,
        time_mask_smooth_ms=time_mask_smooth_ms,
        n_fft=n_fft,
        use_tqdm=verbose,
    )

    logging.info(f"Applying noise reduction and saving to: {output_path}")

    for recording in tqdm(recordings_denoised, desc="Denoising", unit="file"):
        try:
            audio = recording.load_audio()
            output_file = output_path / f"{recording.id}.{output_format.lower()}"

            save_audio(
                dest=str(output_file),
                src=audio,
                sampling_rate=recording.sampling_rate,
                format=output_format.lower(),
            )

            if verbose:
                logging.debug(f"Saved: {output_file}")

        except Exception as e:
            logging.error(f"Failed to process {recording.id}: {e}")
            if verbose:
                import traceback

                traceback.print_exc()
            continue

    logging.info(f"Done! Processed {len(recordings)} files saved to {output_path}")


if __name__ == "__main__":
    denoise()
