# Installation

## Requirements
- Python >= 3.10 (>= 3.12 recommended)
- GCC >= 11 (>= 13 recommended)

## Boost C++ Libraries
Boost is now bundled in the `third_party/` directory. You do not need to install Boost separately.

## Install via pip
```bash
pip install ouxinfo
```

## Install via conda-forge
```bash
conda install -c conda-forge ouxinfo
```

## Install via mamba
```bash
mamba install -c conda-forge ouxinfo
```

## Install via pixi
```bash
pixi add ouxinfo
```

## Install locally
```bash
pip install .
```

## Free-threaded Python (no GIL)
The C++ backend declares that it does not need the GIL, so on a free-threaded
interpreter (`python3.13t`, `python3.14t`) `import ouxinfo` keeps the GIL
disabled and estimators can be called from several Python threads in parallel.
Build it the same way with the free-threaded interpreter:
```bash
python3.14t -m pip install .
```
Each call still uses OpenMP internally (`n_threads` for the causal maps,
`OMP_NUM_THREADS` otherwise), so limit the OpenMP threads per call when you
run many Python threads at once to avoid oversubscribing the CPU.

## Python dependencies
These are installed automatically via pip:
- pybind11
- numpy
- scipy
- matplotlib
- joblib
- tqdm

## C++ dependencies
- Boost (bundled in `third_party/`)
- nanoflann (included in this `ouxinfo/`)

## Notes
- No additional system-level installation of Boost is required.
- The build process will automatically use the bundled Boost headers.
