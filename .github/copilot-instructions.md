## Project Overview

`ftoolss` provides high-performance C-extension local image filters (`fmedian`, `fsigma`) for cosmic ray detection. The architecture separates 2D and 3D implementations into parallel modules that share a unified Python API.

## Architecture Pattern: Parallel 2D/3D Modules

Four parallel C extension modules with identical structure:

- `fmedian/` (2D median) and `fmedian3/` (3D median)
- `fsigma/` (2D sigma) and `fsigma3/` (3D sigma)

## Architecture Pattern: Unified Precision with Preprocessor Macros

The `fmpfit` module uses compile-time macro selection for f32/f64 precision:

**Unified source files:**

- `cmpfit-1.5/mpfit.h` and `mpfit.c` ? core MPFIT with `MPFIT_FLOAT` macro
- `fmpfit/gaussian_deviate.c` ? Gaussian model with macros: `GD_FUNC_NAME`, `gd_real`, `GD_EXP`

**Build configuration in setup.py:**

```python
# f64 build (default)
Extension('fmpfit_f64_ext', sources=[...])

# f32 build
Extension('fmpfit_f32_ext', sources=[...], define_macros=[('MPFIT_FLOAT', '1')])
```

**Naming convention:** All Python wrappers use `*_pywrap` suffix:

- `fmpfit_pywrap`, `fmpfit_f64_pywrap`, `fmpfit_f32_pywrap` (single spectrum)
- `fmpfit_block_pywrap`, `fmpfit_f64_block_pywrap`, `fmpfit_f32_block_pywrap` (block fitting)

**Each module contains:**

- `*_ext.c` - Python/C API extension using NumPy C API
- `__init__.py` - Module loader and Python wrapper
- `example_*.py` - Standalone usage examples
- `test_*.py` - Module-specific tests

**Unified API dispatch in `src/ftoolss/__init__.py`:**

```python
def fmedian(input_array, window_size: tuple, exclude_center: int = 0):
    if len(window_size) == 2:
        return fmedian2d(arr, xsize, ysize, exclude_center)
    elif len(window_size) == 3:
        return fmedian3(arr, xsize, ysize, zsize, exclude_center)
```

Users call `fmedian(arr, (3,3))` or `fmedian(arr, (3,3,3))` - dispatch is automatic.

## Critical Implementation Details

### Sorting Networks (Internal Optimization)

**Location:** `src/ftoolss/sorting/`

The median/sigma filters include sorting.c directly. This provides optimized sorting networks for small arrays (3-27 elements) used in window neighborhoods.

**Key files:**

- `sorting_networks_generated.c` - Auto-generated optimal sorting networks (sort3-sort24)
- `generate_sorting_networks.py` - Python script to generate networks from specifications
- `sorting.c` - Dispatcher that selects sorting network by size or falls back to insertion sort/qsort
- `test_all_sorts.c` - Standalone C test suite comparing networks against qsort

**Critical:** Networks must use indices 0 to N-1 for N elements. The sort11 bug (accessing d[11] for 11 elements) was fixed by replacing with a correct 35-comparator network. Always verify with `test_all_sorts.c`.

**To regenerate networks:**

```bash
cd src/ftoolss/sorting
python3 generate_sorting_networks.py > sorting_networks_generated_new.c
gcc -O2 -o test_all_sorts.exe test_all_sorts.c -lm && ./test_all_sorts.exe
```

### NaN Handling Pattern

All C extensions treat NaN values specially:

1. NaN neighbors are **excluded** from calculations (not counted)
2. If all values in window are NaN ? output NaN
3. `exclude_center=1` excludes center pixel from calculation (for outlier detection)
4. If `exclude_center=1` and no neighbors exist ? use center value if finite

See `tests/test_fmedian_unit.py::test_median_excludes_nan_neighbors` for canonical behavior.

### C Extension Pattern

All `*_ext.c` files follow this structure:

1. Include sorting: `include "../sorting/sorting.c"`
2. Define `compute_median()` or `compute_sigma()` using `sort_doubles(values, count)`
3. Define `check_inputs()` for array validation (dimensions, types, sizes)
4. Main function loops over array, builds window buffer, calls compute function
5. Module init with `PyInit_<module>` and method table

**Data flow:** NumPy array ? `PyArray_DATA()` pointer ? double\* iteration ? window buffer ? sort ? compute ? write result

## Development Workflows

### Building Extensions

```bash
# Activate the project venv (bash/zsh)
source .venv/bin/activate
# or on tcsh:
source .venv/bin/activate.csh

# In-place build (for development/testing)
python setup.py build_ext --inplace

# Install in editable mode
pip install -e .
```

**Important:** The project uses `.venv/` in the workspace root. Check `(.venv)` is shown in the prompt before running commands. Run `build_ext --inplace` after modifying C code before running tests.

### Testing

```bash
# Activate environment first (bash/zsh: source .venv/bin/activate)

# All tests (requires built extensions)
pytest

# Specific test module
pytest tests/test_fmedian_unit.py

# With coverage
pytest --cov=ftoolss --cov-report=html
```

**Test organization:**

- `tests/test_*_unit.py` - Core functionality tests
- `tests/test_*_edge_cases.py` - NaN handling, boundaries, corner cases
- `tests/test_parameter_validation.py` - Input validation
- `tests/test_smoke_integration.py` - End-to-end integration
- Module-level `test_*.py` - Module-specific tests (also run by pytest)

### C Sorting Network Tests

```bash
cd src/ftoolss/sorting
gcc -O2 -o test_all_sorts.exe test_all_sorts.c -lm
./test_all_sorts.exe  # Compares all networks against qsort with 10,000 random tests each
```

## Project Conventions

### Window Size Convention

- Python API accepts full window sizes: `(3, 3)` means 3×3 window
- C implementation converts to half-sizes internally: `xsize_half = xsize / 2`
- All window sizes must be **odd positive integers**

### MUSE 5-point Fits (Note)

- **Context:** Typical MUSE spectral extraction yields about **5 data points** per extracted spectrum.
- **Behavior:** Minimal-point fits (?5 points) are numerically harder and often require more iterations; expect lower per-spectrum throughput compared with larger-m spectra used in benchmarks.
- **Examples:** See `src/ftoolss/fmpfit/example_fmpfit_block_f32_5_N.py` and `src/ftoolss/fmpfit/example_fmpfit_block_f64_5_N.py` for annotated 5-point block-fitting examples and measured throughput on this machine.

### Include Pattern for Sorting

All `*_ext.c` files include sorting via relative path:

```c
include "../sorting/sorting.c"
```

Never link as object file - sorting.c is header-included.

### Array Indexing

- 2D: `data[y * width + x]` (row-major)
- 3D: `data[z * height * width + y * width + x]` (z-y-x order)

### Error Handling

Use `PyErr_SetString()` for validation errors, return NULL to propagate to Python.

## Key Files Reference

- `setup.py` - Defines Extension modules (fmedian, fsigma, fgaussian, fmpfit variants), requires numpy>=1.20
- `src/ftoolss/__init__.py` - Unified API dispatch logic, exports all public functions
- `src/ftoolss/sorting/sorting.c` - Lines 40-130: switch statement for network selection
- `src/ftoolss/fmpfit/cmpfit-1.5/` - Unified MPFIT source (mpfit.h, mpfit.c with MPFIT_FLOAT support)
- `src/ftoolss/fmpfit/gaussian_deviate.c` - Unified Gaussian model with preprocessor macros
- `tests/test_parameter_validation.py` - Canonical validation tests
- `README.md` - User-facing documentation (keep updated with API changes)

## Shell Environment

This project will sometimes use `tcsh` and sometimes `bash`/`zsh`. Check the shell before using shell-specific syntax

## Developer-added instructions (do not modify or delete)

When creating binary executable files, use file extension `.exe` to avoid confusion with source files.

Use a terse style for the README files, try to avoid duplication of information.

Use redirect to top-level file dev_null.txt instead of redirecting to /dev/null, since such redirects cannot be auto-approved by copilot.

Warn me when I'm introducing new features that warrant an increment of the major version number.

Warn me if I'm changing the public API in a way that is not backward compatible.

Favour replace_string_in_file/multi_replace_string_in_file over sed for string replacements in files, since replace_string_in_file is auto-approved by copilot.

Use replace_string_in_file/multi_replace_string_in_file instead of Python scripts for changes, since the former allows user to see and approve each change with keep/undo interface. For scattered individual changes, make them one at a time (or in contiguous groups) so each can be individually reviewed. Never use bulk Python scripts that bypass the VSCode accept/reject interface for file modifications. For complex logic that cannot be easily handled with replace_string_in_file, use Python scripts for analysis and planning (outputting what changes should be made, e.g., as oldString/newString pairs or diffs), then execute those changes using replace_string_in_file/multi_replace_string_in_file so the user can review each change with the keep/undo interface. Do NOT delete the python scripts after use, since that requires approval in VSCode.

Log all prompts, questions and queries completely verbatim into `chats/log.md`, using a header "\n\n\n-------PROMPT YYYY-MM-DD HH:MM : " with the current date and time. Do not leave out any details, do not change the wording of the prompts at all. Then add a single-line summary of your response or actions, as a quote (i.e. line starting with "> "). When my prompts refer to previous prompts, make sure the log file contains enough context to understand the references. When my prompts refer to options you have given (as in "do 1 and 2"), add those options to the log file for context. Summarise your response/actions in a single line after the prompt. Always append the prompt and response summary to `chats/log.md`, even for purely informational questions. Don't print the log entry in the chat, and do not show any echo statement to put the log entry there. Never modify what is already in the log file unless I explicitly ask you to do so.
