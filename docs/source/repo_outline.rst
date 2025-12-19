Repository Outline (Code Logic)
===============================

This page is a developer-oriented map of the ``pty-chi`` repository: what lives where, how
the main objects connect, and what the typical reconstruction execution path looks like.


High-level layout
-----------------

- ``src/ptychi/``: the Python package (core library code)
- ``docs/``: Sphinx documentation (this site)
- ``examples/``: small runnable scripts
- ``tests/``: pytest-based regression and algorithm tests (expect external test data via
  ``PTYCHO_CI_DATA_DIR`` per ``README.rst``)
- ``pyproject.toml`` / ``requirements.txt``: packaging and dependencies


Core runtime architecture
-------------------------

The runtime is organized around four layers:

1. **Options** (configuration): nested dataclasses defining reconstruction settings
2. **Data structures** (state): object / probe / positions / weights stored as Torch modules
3. **Forward model** (physics): simulate diffraction patterns from current state
4. **Reconstructor** (algorithm): iteratively update the state to match measured data

The main “glue” that wires these together is ``ptychi.api.task.PtychographyTask``.


1) Options layer (configuration)
-------------------------------

Options are dataclasses under ``src/ptychi/api/options/`` and ``src/ptychi/api/options/base.py``.
They provide:

- Structured config objects with defaults
- Validation via ``.check(...)``
- JSON-friendly serialization via ``Options.get_dict()`` / ``Options.load_from_dict()``

Key classes/files:

- ``src/ptychi/api/options/task.py``: ``PtychographyTaskOptions`` groups everything for a run
- ``src/ptychi/api/options/base.py``:
  - ``Options`` base class (strict field setting + dict serialization)
  - ``OptimizationPlan`` (epoch scheduling for parameters/features)
  - ``ParameterOptions`` and many feature/constraint option dataclasses

Reconstructor selection is primarily driven by enums + mapping functions:

- ``src/ptychi/api/enums.py``: enum “keys” (devices, dtypes, reconstructor types, etc.)
- ``src/ptychi/maps.py``: maps enum keys to concrete classes (reconstructors, forward models, etc.)


2) State layer: reconstruction parameters + parameter groups
-----------------------------------------------------------

All optimizable/non-optimizable reconstruction variables share a common interface:

- ``src/ptychi/data_structures/base.py``: ``ReconstructParameter``
  - Wraps a tensor (real or complex) as a ``torch.nn.Module``
  - Builds/holds an optimizer (SGD/Adam/...) based on option settings
  - Encodes “when to optimize” via ``OptimizationPlan``
  - Uses ``ComplexTensor`` to store complex values as stacked real/imag parts for better
    compatibility with PyTorch parallel wrappers

Ptychography-specific parameter types:

- ``src/ptychi/data_structures/object.py``: ``PlanarObject`` (2D/multislice object) + constraints
- ``src/ptychi/data_structures/probe.py``: ``Probe`` (OPR modes × incoherent modes × H × W)
- ``src/ptychi/data_structures/probe_positions.py``: ``ProbePositions`` (+ correction/constraints)
- ``src/ptychi/data_structures/opr_mode_weights.py``: ``OPRModeWeights`` (per-position OPR weights)

Parameters are bundled into a “group” that reconstructors and forward models consume:

- ``src/ptychi/data_structures/parameter_group.py``:
  - ``PlanarPtychographyParameterGroup`` is the main bundle used for planar ptychography
  - Provides multi-process synchronization helpers for data/gradients


3) Data layer (measured diffraction patterns)
---------------------------------------------

Measured diffraction patterns are exposed as a ``torch.utils.data.Dataset``:

- ``src/ptychi/io_handles.py``: ``PtychographyDataset``
  - Holds ``patterns`` and ``valid_pixel_mask``
  - Optionally FFT-shifts inputs to match internal conventions
  - Can keep patterns on CPU or on an accelerator device

Batching policies used by iterative reconstructors are also implemented here:

- ``PtychographyCompactBatchSampler``: clusters scan positions to reduce “probe travel” per minibatch
- ``PtychographyUniformBatchSampler``: enforces more uniform spatial sampling (see same file)


4) Forward model layer (physics)
-------------------------------

Forward models are ``torch.nn.Module`` objects that simulate detector-plane intensity.
The default planar ptychography forward model is:

- ``src/ptychi/forward_models.py``: ``PlanarPtychographyForwardModel``
  - Extract object patches around scan positions (integer or subpixel)
  - Combines probe modes (including OPR weights) to produce position-specific probes
  - Handles multislice propagation through the object
  - Propagates to the detector plane (far-field FFT or near-field propagation)
  - Optionally applies detector-plane blur

Propagation primitives live in:

- ``src/ptychi/propagate.py``: ``FourierPropagator``, ``AngularSpectrumPropagator``,
  ``FresnelTransformPropagator``

The forward model stores optional intermediate tensors in an ``IntermediateVariables`` object.
Analytical (non-autodiff) reconstructors rely heavily on these cached intermediates for updates.


5) Reconstructor layer (algorithms + main loop)
-----------------------------------------------

The main iterative loop is implemented in:

- ``src/ptychi/reconstructors/base.py``: ``IterativeReconstructor.run()``

Control flow (simplified):

1. Build dataloader + loss tracker
2. For each epoch:
   - epoch “pre-hooks” (e.g., update preconditioners)
   - for each minibatch:
     - fetch indices + measured patterns
     - run algorithm-specific update step
     - run post-update hooks
   - epoch “post-hooks” (constraints, regularization, housekeeping)
   - log loss, update progress bar, optional movie frames

There are two major algorithm families:

**Analytical iterative** (explicit update rules; no autograd for the main step)

- Base: ``AnalyticalIterativePtychographyReconstructor`` in ``src/ptychi/reconstructors/base.py``
- Implementations:
  - ``src/ptychi/reconstructors/pie.py``: PIE / ePIE / rPIE (object/probe/position updates)
  - ``src/ptychi/reconstructors/lsqml.py``: LSQ-ML (analytical steps + some autodiff for gradients)
  - ``src/ptychi/reconstructors/dm.py``: Difference Map (stores exit wave array; chunked processing)
  - ``src/ptychi/reconstructors/bh.py``: Block-Hessian style updates

These reconstructors typically:

- Call the forward model to get predicted intensities and intermediates
- Perform a reciprocal-space “magnitude replacement” step (when applicable)
- Backpropagate to the sample plane (via inverse propagation)
- Compute and apply object/probe/position updates in real space

**Autodiff-based** (standard PyTorch training loop)

- ``src/ptychi/reconstructors/ad_general.py``: generic autograd reconstructor
- ``src/ptychi/reconstructors/ad_ptychography.py``: ptychography-specific hooks/regularizers

These reconstructors:

- Call forward model → compute loss → ``loss.backward()``
- Step optimizers on the ``ReconstructParameter`` objects
- Optionally run additional regularizer backward passes


6) Task orchestration (the typical entrypoint)
---------------------------------------------

The standard user-facing orchestration object is:

- ``src/ptychi/api/task.py``: ``PtychographyTask``

Its build pipeline wires together the entire stack:

1. Seed + deterministic settings (torch/numpy/python)
2. Default device/dtype selection (single device or multi-process rank placement)
3. Dataset construction (``PtychographyDataset``)
4. Parameter object construction:
   - object (regular or deep-image-prior-backed)
   - probe (regular / synthesis-dict-learn / deep-image-prior-backed)
   - probe positions + correction options
   - OPR weights
5. Parameter group creation (``PlanarPtychographyParameterGroup``)
6. Reconstructor selection via ``ptychi.maps`` and build

After running, ``PtychographyTask`` provides “safe” getters like ``get_data()`` and
``get_data_to_cpu()`` to fetch detached results.


Parallelism and devices
----------------------

There are two distinct parallelization paths:

- **Single-process, multi-GPU (DataParallel)**: used primarily by analytical reconstructors via
  ``torch.nn.DataParallel`` wrapping of the update step module (see ``src/ptychi/reconstructors/base.py``).
- **Multi-process (torch.distributed)**: used for some reconstructors via ``torchrun``; helpers live in
  ``src/ptychi/parallel.py`` and are used by tasks/parameter groups to synchronize buffers.

Device abstraction is centralized in:

- ``src/ptychi/device.py``: ``AcceleratorModuleWrapper`` (supports non-CUDA accelerators where available)


Timing + movies (instrumentation)
---------------------------------

- ``src/ptychi/timing/``: lightweight profiling via a ``@timer`` decorator (see ``timer_utils.py``)
- ``src/ptychi/movies/``: optional reconstruction movie generation (installed via the ``movies`` extra)


Extending the repository (where to add things)
----------------------------------------------

Adding a new ptychography reconstructor typically touches:

1. ``src/ptychi/reconstructors/``: implement the algorithm class
2. ``src/ptychi/api/options/``: define a matching options dataclass (and validation in ``.check``)
3. ``src/ptychi/api/enums.py`` + ``src/ptychi/maps.py``: register enum + map to the new class
4. ``docs/source/``: add/extend documentation pages
5. ``tests/``: add focused regression tests (ideally using existing patterns in the test suite)

