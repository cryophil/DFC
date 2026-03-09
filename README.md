# dfc (Diffraction Format Converter) — v1.0.0

## What it does

`dfc` scans a folder for the following image formats:

- **SMV** (`*.img`,`*.smv`)
- **MRC** (`*.mrc`)
- **TIFF** (`*.tif`, `*.tiff`)

It converts all found files into the specified output format(s), or into all supported formats if none are explicitly requested.

Supported input extensions: `.smv`, `.img`, `.mrc`, `.tif`, `.tiff`.

Converts preserve the original bit depth (e.g., 16-bit input stays 16-bit output) and attempt to carry over as much header metadata as is compatible with the output format.

## How to use

### Basic usage (convert all found files to all supported formats)

```bash
python3 dfc.py /path/to/input_folder
```

This will create a subfolder in the input folder:

```
/path/to/input_folder/converted
```

and write converted files there.

### Convert to specific formats only

```bash
python3 dfc.py /path/to/input_folder --formats mrc tif
```

This will convert all found images into **MRC** and **TIFF** only.

### Specify a custom output directory

```bash
python3 dfc.py /path/to/input_folder --out /path/to/output_folder
```

### Default output formats (when --formats is not given)

By default, dfc converts each input into the other two formats (it does not re-write the same format):

- Input `*.tif` / `*.tiff` → output `*.mrc`, `*.img`
- Input `*.mrc` → output `*.tif`, `*.img`
- Input `*.img` / `*.smv` → output `*.mrc`, `*.tif`

### Control overwriting

By default, if an output file already exists, `dfc` will prompt you before overwriting it.

To overwrite all existing files automatically, pass:

```bash
python3 dfc.py /path/to/input_folder --yes
```

### Dependency installation

By default, `dfc` will check for required Python packages (`fabio`, `mrcfile`, `numpy`) and will prompt to install them if they are missing.

- To disable automatic checking and installation:

```bash
python3 dfc.py /path/to/input_folder --no-auto-install
```

- To automatically install missing dependencies without prompting:

```bash
python3 dfc.py /path/to/input_folder --yes-install
```

If installation succeeds, dfc will exit and you must re-run the command so the new packages are picked up.

### Check help text (from the help file)

```bash
python3 dfc.py --help-file
```

## Dependencies

This script uses `fabio` to read/write most of the supported formats.

It also uses `mrcfile` to write MRC output files, and optionally `cupy` for GPU-backed conversions when an NVIDIA GPU is present.

`--formats smv` is treated as an alias for `--formats img` (the default SMV-like output format is `.img`).

If dependencies are missing, dfc can prompt to install them automatically (or do it silently with `--yes-install`). If installation succeeds, you must re-run the command so the newly installed packages are imported.

The script can automatically install missing dependencies, but you can also install them manually:

```bash
python3 -m pip install fabio mrcfile numpy cupy
```

## How dfc is structured (for readers / contributors)

If you'd like to understand or extend `dfc`, here is a high-level roadmap of the code layout:

- **Entry point**: `dfc.py` is the single script. It defines `main()` and is executed when run as a script.

- **Argument parsing**: `main()` calls `_parse_args()`, which builds the CLI options (input folder, formats, output folder, overwrite behavior, dependency handling, verbosity).

- **Dependency management**:
  - `_ensure_dependencies()` checks for the required packages (`fabio`, `mrcfile`, `numpy`), and can optionally install missing packages.
  - If dependencies are installed at runtime, dfc exits with a message asking you to rerun (so the new packages are imported cleanly).

- **Scanning the input folder**:
  - `_scan_for_images()` walks the input directory (non-recursive) and finds files with supported extensions.
  - It validates candidates using `fabio.open()` to avoid processing files that merely have the right extension but aren’t real images.

- **Format normalization**:
  - `_normalize_format()` turns things like `SMV`, `.tif`, or `tiff` into canonical internal format keys (`img`, `tif`, `mrc`).
  - `--formats smv` is treated as `--formats img` (since output is `.img`).

- **Loading images**:
  - `_load_image()` uses `fabio` to read the file and returns the raw pixel array, header metadata, original dtype, and any comment.
  - If an NVIDIA GPU is available (detected via `cupy`), it can convert the data into a CuPy array for in-memory processing.

- **Writing images**:
  - `_write_image()` writes out to the target format:
    - TIFF via `fabio.tifimage.TifImage`
    - IMG via `fabio.dtrekimage.DtrekImage`
    - MRC via `mrcfile` (since `fabio` doesn't write MRC)
  - It attempts to preserve the original dtype and comment/header metadata where possible.

- **Conversion loop**:
  - `main()` collects all detected images, then loops over them, calling `_convert_file()`.
  - `_convert_file()` decides which output formats to create (default: the two formats other than the source), handles overwrite checks, and calls `_write_image()`.

- **Logging & user feedback**:
  - `dfc` uses the `logging` module to report progress.
  - The `--verbose` flag enables debug-level output (e.g., showing the actual pip command run when installing dependencies).

This should give you enough context to jump into the code and extend support for new formats, change conversion behavior, or improve performance.
