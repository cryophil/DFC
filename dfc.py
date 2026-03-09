#!/usr/bin/env python3
"""dfc - diffraction format converter (SMV/MRC/TIFF)

This tool scans an input folder for .smv, .mrc, .tif, .tiff, and .img files and converts
between those formats. It will create an output folder (either provided, or
`<input>/converted`) and write converted files there.

It also checks for NVIDIA GPUs (via CuPy). If a GPU is available, it will use it
for the in-memory array work, otherwise it will run on CPU.

Usage:
    python dfc.py <input_dir> [--out OUTPUT] [--formats mrc smv tif]

If --formats is not provided, all three formats will be generated for each file
(found in the input folder).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple


_LOG = logging.getLogger("dfc")

# Project version
__version__ = "1.0.0"

# The help file that describes usage, examples, and dependencies.
# This file is optional, but if present it is used by the --help-file switch.
HELP_FILE_NAME = "HELP.md"


def _print_help_file() -> None:
    """Print the contents of the help file (if present) and exit."""

    help_path = Path(__file__).resolve().with_name(HELP_FILE_NAME)
    if help_path.exists():
        print(help_path.read_text(encoding="utf-8"))
        return

    print(
        "Help file not found: {help_file}\n"
        "You can still get basic CLI usage by running: python dfc.py --help".format(
            help_file=help_path
        )
    )


def _pip_install(packages: List[str]) -> None:
    """Install Python packages into the current environment using pip."""
    import subprocess

    cmd = [sys.executable, "-m", "pip", "install", "--upgrade"] + packages
    _LOG.info("Installing missing dependencies: %s", ", ".join(packages))

    try:
        _LOG.debug("Running command: %s", " ".join(cmd))
        subprocess.check_call(cmd)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Failed to install required Python packages: %s" % ", ".join(packages)
        ) from exc


def _has_nvidia_smi() -> bool:
    """Return True if `nvidia-smi` is available on PATH.

    This is a lightweight heuristic to avoid importing/initializing CuPy on
    systems that clearly do not have an NVIDIA GPU.
    """

    import subprocess

    try:
        subprocess.run(
            ["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        return True
    except Exception:
        return False


def _find_gpu() -> bool:
    """Return True if an NVIDIA GPU is available and CuPy can be used.

    This function avoids importing CuPy unless there is a reasonable chance an
    NVIDIA GPU is present (based on the presence of `nvidia-smi`).
    """

    if not _has_nvidia_smi():
        return False

    try:
        import cupy  # type: ignore

        count = cupy.cuda.runtime.getDeviceCount()
        return count > 0
    except Exception:
        return False


def _ensure_dependencies(allow_install: bool = True, prompt_install: bool = True) -> bool:
    """Ensure required Python dependencies are installed.

    Returns True if dependencies were installed during this run.

    If `allow_install` is False, this function will only check for missing
    dependencies and will raise an error if any are missing.

    If `prompt_install` is True and the terminal is interactive, the user will
    be prompted before installing missing packages.
    """

    missing: list[str] = []

    # Required for image reading/writing.
    try:
        import fabio  # noqa: F401
    except ImportError:
        missing.append("fabio")

    try:
        import mrcfile  # noqa: F401
    except ImportError:
        missing.append("mrcfile")

    try:
        import numpy  # noqa: F401
    except ImportError:
        missing.append("numpy")

    if not missing:
        return False

    msg = (
        "Missing required Python packages: %s. "
        "Install them with `python -m pip install %s`."
        % (", ".join(missing), " ".join(missing))
    )

    if not allow_install:
        raise RuntimeError(msg)

    # If we're not running interactively, don't attempt to prompt.
    interactive = sys.stdin is not None and sys.stdin.isatty()

    if prompt_install and interactive:
        answer = input(
            f"{msg}\nInstall now? [y/N]: "
        ).strip().lower()
        if answer not in {"y", "yes"}:
            raise RuntimeError(
                "Dependencies are missing and installation was not confirmed. "
                "Rerun with the required packages installed."
            )

    try:
        _pip_install(missing)
    except RuntimeError as exc:
        raise RuntimeError(
            "Failed to install dependencies. "
            "Check your network/permissions and try again. "
            "You can also install manually: python -m pip install %s" % " ".join(missing)
        ) from exc

    # Installation succeeded; instruct the user to restart.
    _LOG.info(
        "Dependencies installed (%s). Please re-run dfc to continue.",
        ", ".join(missing),
    )
    return True


def _find_gpu() -> bool:
    """Return True if an NVIDIA GPU is available via CuPy.

    This function is used to decide whether to use GPU-backed arrays for
    conversion (via CuPy) or to rely solely on CPU (NumPy).
    """

    try:
        import cupy  # type: ignore

        count = cupy.cuda.runtime.getDeviceCount()
        return count > 0
    except Exception:
        return False


def _ensure_dir(path: Path) -> None:
    """Create the directory (and parents) if it does not already exist.

    This is used for creating the output directory.
    """

    path.mkdir(parents=True, exist_ok=True)


def _scan_for_images(input_dir: Path) -> List[Path]:
    """Scan the input directory (non-recursive) for supported image files.

    This looks for files whose suffix matches one of the supported file types
    (SMV/MRC/TIFF/IMG). To avoid false positives (e.g., a random file renamed to
    ".tif"), we attempt to open each candidate with fabio and skip those that
    fail.

    The returned list is sorted so conversion order is deterministic.
    """

    extensions = {".smv", ".img", ".mrc", ".tif", ".tiff"}
    paths: List[Path] = []

    try:
        import fabio
    except Exception:
        fabio = None  # type: ignore

    _LOG.info("Scanning %s for supported image files...", input_dir)
    start = time.perf_counter()

    # Walk the directory (non-recursive) and collect supported files.
    scanned = 0
    for entry in input_dir.iterdir():
        scanned += 1
        if scanned % 10 == 0:
            _LOG.info("Scanning... checked %d files so far", scanned)

        if not entry.is_file() or entry.suffix.lower() not in extensions:
            continue

        # Validate that the file is actually readable by fabio, if available.
        if fabio is not None:
            try:
                fabio.open(entry).close()
            except Exception:
                # Skip files that are not valid images despite having a supported extension.
                continue

        paths.append(entry)

    # Sort file names for deterministic processing order.
    paths = sorted(paths)
    elapsed = __import__("time").perf_counter() - start
    _LOG.info(
        "Found %d supported image file(s) in %.2f seconds.", len(paths), elapsed
    )
    return paths


def _normalize_format(fmt: str) -> str:
    """Normalize a format string to the canonical internal representation.

    This function also maps the legacy SMV file extension to the more common
    D*TREK/IMG representation (so `--formats smv` produces `.img` output).
    """

    # Allow inputs like ".tif" or "TIF" and normalize them.
    fmt = fmt.lower().strip().lstrip('.')

    # Treat SMV as an alias for IMG; the underlying writer uses the D*TREK
    # format and will produce `.img` files.
    if fmt == "smv":
        fmt = "img"

    if fmt == "tiff":
        fmt = "tif"

    return fmt


def _format_from_path(path: Path) -> str:
    return _normalize_format(path.suffix)


def _target_filename(src: Path, target_format: str) -> str:
    """Create a filename for the converted output file.

    We keep the original stem (base name without extension) and replace the
    extension with the requested format.
    """

    stem = src.stem
    if target_format == "tif":
        ext = ".tif"
    else:
        ext = f".{target_format}"
    return stem + ext


def _load_image(path: Path, use_gpu: bool) -> Tuple["numpy.ndarray", dict, "numpy.dtype", Optional[str]]:
    """Load an image file and return an array, header metadata, dtype, and comment.

    The returned array is either a NumPy array or a CuPy array (if GPU
    acceleration is enabled). We also return the original dtype so that we can
    preserve the bit depth and dynamic range in the output file.
    """

    try:
        import fabio
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: fabio is required to read/write MRC/SMV/TIFF. "
            "Install it with `pip install fabio`."
        ) from exc

    # Use fabio to read the file and extract raw pixel data.
    reader = fabio.open(path)
    data = reader.data
    header = getattr(reader, "header", {}) or {}
    comment = getattr(reader, "comment", None)

    # Track the original dtype so we can preserve bit depth later.
    orig_dtype = data.dtype

    # When GPU acceleration is enabled, convert the array to a CuPy array.
    if use_gpu:
        try:
            import cupy as cp  # type: ignore

            data = cp.asarray(data)
        except Exception:
            # If GPU conversion fails for any reason, fall back to CPU arrays.
            use_gpu = False

    return data, header, orig_dtype, comment


def _write_image(
    data: "numpy.ndarray",
    header: dict,
    out_path: Path,
    fmt: str,
    orig_dtype: "numpy.dtype",
    comment: Optional[str],
) -> None:
    """Write the numpy array to disk in the requested format.

    This function attempts to preserve the original bit depth / dynamic range
    by keeping the same dtype where possible.

    If the array is a CuPy array, it is converted back to NumPy before writing.
    """

    try:
        import fabio
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: fabio is required to read/write MRC/SMV/TIFF. "
            "Install it with `pip install fabio`."
        ) from exc

    # If our data is a CuPy array, convert it back to NumPy for fabio.
    try:
        import cupy as cp  # type: ignore

        if hasattr(data, "get"):
            data = data.get()
    except Exception:
        # If CuPy is missing or conversion fails, proceed with whatever data we have.
        pass

    # Normalize the format string so callers may pass in things like ".tiff".
    fmt = _normalize_format(fmt)

    # Validate supported format.
    if fmt not in {"tif", "mrc", "img"}:
        raise ValueError(f"Unsupported output format: {fmt}")

    # Convert CuPy arrays back to NumPy arrays (fabio expects NumPy data).
    try:
        import cupy as cp  # type: ignore

        if hasattr(data, "get"):
            data = data.get()
    except Exception:
        # Not a CuPy array or CuPy missing; proceed with raw data.
        pass

    # Preserve the original bit depth/dtype when possible.
    try:
        import numpy as np

        if hasattr(data, "dtype") and data.dtype != orig_dtype:
            data = data.astype(orig_dtype, copy=False)
    except Exception:
        # If numpy is unavailable or casting fails, proceed with whatever data we have.
        pass

    # Ensure the parent directory exists before writing.
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Normalize the format string so callers may pass in things like ".tiff".
    fmt = fmt.lower().strip().lstrip('.')

    # Write using a format-specific writer.
    if fmt == "tif":
        # FabIO supports writing TIFF via its TifImage class.
        from fabio.tifimage import TifImage  # type: ignore

        writer = TifImage(data=data, header=header)
        if comment is not None:
            writer.comment = comment
        writer.write(str(out_path))

    elif fmt == "img":
        # We use the D*TREK writer for IMG-style output.
        from fabio.dtrekimage import DtrekImage  # type: ignore

        writer = DtrekImage(data=data, header=header)
        if comment is not None:
            writer.comment = comment
        writer.write(str(out_path))

    elif fmt == "mrc":
        # FabIO does not implement an MRC writer, so use the mrcfile package.
        try:
            import mrcfile  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency: mrcfile is required to write MRC output. "
                "Install it with `pip install mrcfile`."
            ) from exc

        # Convert to a NumPy array (mrcfile requires NumPy-backed arrays).
        try:
            import numpy as np  # type: ignore

            data = np.asarray(data)
        except Exception:
            pass

        # Create the MRC file, overwriting if it already exists.
        with mrcfile.new(out_path, overwrite=True) as mrc:
            mrc.set_data(data.astype(orig_dtype, copy=False))
            if comment is not None:
                try:
                    mrc.comment = comment
                except Exception:
                    pass

    else:
        raise ValueError(f"Unsupported output format: {fmt}")


def _ask_overwrite(path: Path) -> bool:
    """Ask the user whether to overwrite an existing file.

    Returns True if the file should be overwritten.
    """

    if not sys.stdin or not sys.stdin.isatty():
        # Non-interactive mode: do not overwrite by default.
        return False

    prompt = f"File already exists: {path}. Overwrite? [y/N]: "
    try:
        resp = input(prompt).strip().lower()
    except EOFError:
        return False
    return resp in {"y", "yes"}


def _convert_file(
    src: Path,
    out_dir: Path,
    output_formats: Set[str],
    use_gpu: bool,
    force_overwrite: bool,
    explicit_formats: bool,
) -> None:
    """Convert a single source file into one or more target formats.

    The function loads the source file once and then writes it in every
    requested target format.

    When output formats are not explicitly requested (the user did not pass
    --formats), the default behavior is to convert into the *other* two formats
    (e.g., if the input is .tif, output is .mrc + .img).

    If the target format matches the source format, the file is copied rather
    than re-encoded, but this will only happen if the user explicitly requested
    that format.
    """

    src_fmt = _format_from_path(src)

    # If no formats are explicitly requested, generate all supported outputs.
    # Note: SMV is treated as an alias for IMG; output files will use the .img extension.
    if not output_formats:
        output_formats = {"mrc", "img", "tif"}

    available_targets = set(output_formats)

    # When the user did not explicitly request formats, convert into the two
    # alternate formats (i.e., exclude the source file's format).
    if not explicit_formats:
        available_targets.discard(src_fmt)

    _LOG.info("Converting %s -> %s", src, ", ".join(sorted(available_targets)))

    # Load the source file into an array, optionally using the GPU.
    data, header, orig_dtype, comment = _load_image(src, use_gpu)

    for fmt in sorted(available_targets):
        target_name = _target_filename(src, fmt)
        out_path = out_dir / target_name

        # If the requested format matches the source, just copy the file instead
        # of re-encoding it.
        if fmt == src_fmt:
            if out_path.exists() and not force_overwrite:
                if _ask_overwrite(out_path):
                    _LOG.debug("Overwriting existing file: %s", out_path)
                else:
                    _LOG.debug("Skipping existing file: %s", out_path)
                    continue
            _LOG.debug("Copying %s -> %s", src, out_path)
            out_path.write_bytes(src.read_bytes())
            continue

        if out_path.exists() and not force_overwrite:
            if _ask_overwrite(out_path):
                _LOG.debug("Overwriting existing file: %s", out_path)
            else:
                _LOG.debug("Skipping existing file: %s", out_path)
                continue

        try:
            _write_image(data, header, out_path, fmt, orig_dtype, comment)
        except Exception as exc:
            _LOG.error("Failed to write %s: %s", out_path, exc)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dfc",
        description=(
            "Convert between SMV/IMG, MRC, and TIFF image formats.\n"
            "By default, each input file is converted into the other two formats.\n"
            "Use --formats to override output selections.\n"
            "Use --help-file to display the full help document."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # The input directory is required; this is where dfc will look for source images.
    parser.add_argument(
        "input_dir",
        nargs="?",
        help="Input directory to scan for .smv, .mrc, .tif, .tiff files",
    )

    # Optional output directory. If not set, output is written to <input_dir>/converted.
    parser.add_argument(
        "--out",
        dest="out",
        help="Output directory to write converted files (default: <input>/converted)",
    )

    # Allow selecting which formats to generate.
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["mrc", "smv", "img", "tif", "tiff"],
        help=(
            "Target output formats. If not provided, each input file is converted "
            "into the other two formats (e.g., input .tif → output .mrc + .img).\n"
            "SMV is treated as an alias for IMG (output will be .img)."
        ),
    )

    # Provides a way to show detailed usage text from the help file.
    parser.add_argument(
        "--help-file",
        action="store_true",
        help="Print the external help file (HELP.md) and exit.",
    )

    parser.add_argument(
        "--no-auto-install",
        action="store_true",
        help="Do not attempt to install missing dependencies automatically.",
    )

    parser.add_argument(
        "--yes-install",
        action="store_true",
        help="Automatically install missing dependencies without prompting.",
    )

    parser.add_argument(
        "--yes",
        action="store_true",
        dest="yes",
        help="Automatically overwrite existing output files without prompting.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s %(message)s",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    _LOG.info("dfc v%s starting", __version__)

    # If the user requested the help file, print it and exit early.
    if args.help_file:
        _print_help_file()
        return 0

    # Prevent running without an input directory.
    if not args.input_dir:
        _LOG.error(
            "No input directory provided. Run `python dfc.py --help` for usage details."
        )
        return 2

    # Ensure required packages are installed before proceeding.
    _LOG.info("Checking required dependencies...")
    try:
        installed = _ensure_dependencies(
            allow_install=not args.no_auto_install,
            prompt_install=not args.yes_install,
        )
        if installed:
            # If we installed anything, require a restart to ensure imports
            # and environment are consistent.
            _LOG.info(
                "Installed missing dependencies; please rerun dfc to continue."
            )
            return 3
        _LOG.info("All dependencies are available.")
    except RuntimeError as exc:
        _LOG.error(str(exc))
        return 1

    # Resolve the input directory path and validate it.
    input_dir = Path(args.input_dir).expanduser().resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        _LOG.error("Input directory does not exist: %s", input_dir)
        return 1

    # Choose the output directory. Default is a subdirectory named `converted`.
    out_dir = (
        Path(args.out).expanduser().resolve()
        if args.out
        else input_dir / "converted"
    )

    _ensure_dir(out_dir)

    # Determine which output formats we should generate.
    # If the user does not specify any formats, we default to converting into
    # the other two formats (e.g., input .tif -> output .mrc + .img).
    explicit_formats = args.formats is not None

    output_formats: Set[str]
    if explicit_formats:
        output_formats = {_normalize_format(x) for x in args.formats}
    else:
        output_formats = {"mrc", "img", "tif"}

    # Detect GPU availability to optionally use CuPy-backed arrays.
    use_gpu = _find_gpu()
    if use_gpu:
        _LOG.info("NVIDIA GPU detected; will use GPU-backed arrays via CuPy.")
    else:
        _LOG.info("No NVIDIA GPU detected; running on CPU.")

    # Collect supported input files.
    files = _scan_for_images(input_dir)
    if not files:
        _LOG.warning("No supported image files found in %s", input_dir)
        return 0

    # Convert each file into the requested output formats.
    # Show a simple progress indicator while converting.
    total_files = len(files)
    for idx, p in enumerate(files, start=1):
        _LOG.info("[%d/%d] Processing %s", idx, total_files, p.name)
        _convert_file(
            p,
            out_dir,
            output_formats,
            use_gpu,
            args.yes,
            explicit_formats,
        )

    _LOG.info("Conversion complete. Output written to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
