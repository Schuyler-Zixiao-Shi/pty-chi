#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple


def _toml_load(path: Path) -> dict:
    try:
        import tomllib  # py3.11+
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("Python >= 3.11 is required (tomllib not found).") from exc
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _load_h5_dataset(file_path: str, key: str) -> Any:
    import h5py

    with h5py.File(file_path, "r") as f:
        if key not in f:
            raise KeyError(f"HDF5 key not found: {key!r} in {file_path!r}")
        return f[key][...]


def _load_h5_attr(file_path: str, group: str, attr: str) -> Any:
    import h5py

    with h5py.File(file_path, "r") as f:
        if group not in f:
            raise KeyError(f"HDF5 group not found: {group!r} in {file_path!r}")
        g = f[group]
        if attr not in g.attrs:
            raise KeyError(f"HDF5 attr not found: {attr!r} in group {group!r} ({file_path!r})")
        return g.attrs[attr]


def _as_complex(arr):
    import numpy as np

    if np.iscomplexobj(arr):
        return arr
    if arr.ndim >= 1 and arr.shape[-1] == 2 and arr.dtype.kind in ("f", "i", "u"):
        return arr[..., 0] + 1j * arr[..., 1]
    raise ValueError(
        "Expected a complex array (complex dtype) or a real array with last dimension size 2 (re/im). "
        f"Got dtype={arr.dtype}, shape={arr.shape}."
    )


def _load_array_from_file(path: str, key: str = ""):
    import numpy as np

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    suffix = p.suffix.lower()
    if suffix == ".npy":
        return np.load(p)
    if suffix == ".npz":
        z = np.load(p)
        if not key:
            raise ValueError(f"{path!r} is .npz; you must provide `key`.")
        if key not in z:
            raise KeyError(f"Key {key!r} not found in {path!r}. Available: {sorted(z.files)}")
        return z[key]
    if suffix in (".h5", ".hdf5"):
        if not key:
            raise ValueError(f"{path!r} is HDF5; you must provide `key` (dataset name).")
        return _load_h5_dataset(str(p), key)
    raise ValueError(f"Unsupported file type: {path!r} (supported: .npy, .npz, .h5/.hdf5)")


def _get_required_table(cfg: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    v = cfg.get(name)
    if not isinstance(v, Mapping):
        raise ValueError(f"Missing or invalid [{name}] section in config.")
    return v


def _maybe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, str) and v.strip().lower() in ("", "none"):
        return None
    if isinstance(v, str) and v.strip().lower() in ("inf", "+inf", "infinity"):
        return math.inf
    return float(v)


def load_ptychodus_inputs(cfg: Mapping[str, Any]) -> Tuple[Any, Any, float, Any, Any, Optional[Any]]:
    input_cfg = _get_required_table(cfg, "input")
    if input_cfg.get("format") != "ptychodus_hdf5":
        raise ValueError('Only input.format="ptychodus_hdf5" is supported by this template.')

    dp_file = str(input_cfg.get("dp_file", ""))
    para_file = str(input_cfg.get("para_file", ""))
    if not dp_file or not para_file:
        raise ValueError("input.dp_file and input.para_file must be set.")

    pcfg = _get_required_table(input_cfg, "ptychodus")
    patterns = _load_h5_dataset(dp_file, str(pcfg.get("dp_key", "dp")))
    probe = _load_h5_dataset(para_file, str(pcfg.get("probe_key", "probe")))

    pos_y_m = _load_h5_dataset(para_file, str(pcfg.get("probe_position_y_m_key", "probe_position_y_m")))
    pos_x_m = _load_h5_dataset(para_file, str(pcfg.get("probe_position_x_m_key", "probe_position_x_m")))

    pixel_size_m = float(
        _load_h5_attr(
            para_file,
            group=str(pcfg.get("object_group", "object")),
            attr=str(pcfg.get("pixel_size_attr", "pixel_height_m")),
        )
    )

    valid_pixel_mask = None
    mask_key = str(pcfg.get("valid_pixel_mask_key", "") or "").strip()
    if mask_key:
        valid_pixel_mask = _load_h5_dataset(dp_file, mask_key)

    return patterns, probe, pixel_size_m, pos_y_m, pos_x_m, valid_pixel_mask


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a Pty-chi reconstruction from a TOML parameter file."
    )
    parser.add_argument("config", type=str, help="Path to TOML config.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Only load/validate inputs; do not run."
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    cfg = _toml_load(cfg_path)

    out_cfg = _get_required_table(cfg, "output")
    out_dir = Path(str(out_cfg.get("dir", ""))).expanduser()
    if not str(out_dir):
        raise ValueError("output.dir must be set.")
    out_dir.mkdir(parents=True, exist_ok=True)

    patterns, probe, pixel_size_m, pos_y_m, pos_x_m, valid_pixel_mask = load_ptychodus_inputs(cfg)

    init_cfg = _get_required_table(cfg, "init")
    subtract_position_mean = bool(init_cfg.get("subtract_position_mean", False))
    scale_probe_to_data = bool(init_cfg.get("scale_probe_to_data", True))
    additional_opr_modes = int(init_cfg.get("additional_opr_modes", 0))

    import numpy as np
    import torch
    import ptychi.api as api
    from ptychi.api.task import PtychographyTask
    import ptychi.utils as utils

    positions_m = np.stack([pos_y_m, pos_x_m], axis=1)
    positions_px = positions_m / pixel_size_m
    if subtract_position_mean:
        positions_px = positions_px - positions_px.mean(axis=0)

    if probe.ndim == 3:
        probe = probe[None, ...]  # add OPR dim (n_opr_modes=1)
    probe = _as_complex(probe).astype(np.complex64, copy=False)
    if additional_opr_modes > 0:
        probe = utils.add_additional_opr_probe_modes_to_probe(
            utils.to_tensor(probe), n_opr_modes_to_add=additional_opr_modes
        )
        probe = utils.to_numpy(probe)
    if scale_probe_to_data:
        probe = utils.rescale_probe(probe, patterns)

    physics_cfg = _get_required_table(cfg, "physics")
    free_space_propagation_distance_m = _maybe_float(physics_cfg.get("free_space_propagation_distance_m", "inf"))
    wavelength_m = float(physics_cfg.get("wavelength_m"))
    fft_shift = bool(physics_cfg.get("fft_shift", True))

    algo_cfg = _get_required_table(cfg, "algorithm")
    options_class_name = str(algo_cfg.get("options_class", "LSQMLOptions"))
    try:
        options_cls = getattr(api, options_class_name)
    except AttributeError as exc:
        raise ValueError(
            f"Unknown algorithm.options_class={options_class_name!r}. "
            "Expected something exported by `ptychi.api` (e.g., LSQMLOptions)."
        ) from exc
    options = options_cls()

    settings = cfg.get("settings", {})
    if settings:
        if not isinstance(settings, Mapping):
            raise ValueError("[settings] must be a TOML table.")
        options.load_from_dict(dict(settings))

    # Data options
    options.data_options.data = patterns
    options.data_options.valid_pixel_mask = valid_pixel_mask
    options.data_options.wavelength_m = wavelength_m
    options.data_options.free_space_propagation_distance_m = free_space_propagation_distance_m
    options.data_options.fft_shift = fft_shift

    # Probe positions (pixels; y then x)
    options.probe_position_options.position_y_px = positions_px[:, 0]
    options.probe_position_options.position_x_px = positions_px[:, 1]

    # Probe initial guess
    options.probe_options.initial_guess = probe

    # Object initial guess (either from file, or generated)
    obj_file = str(init_cfg.get("object_file", "") or "").strip()
    obj_key = str(init_cfg.get("object_key", "") or "").strip()
    if obj_file:
        obj = _load_array_from_file(obj_file, key=obj_key)
        obj = _as_complex(obj).astype(np.complex64, copy=False)
        if obj.ndim == 2:
            obj = obj[None, ...]
    else:
        object_method = str(init_cfg.get("object_method", "ones_noise"))
        n_slices = int(init_cfg.get("object_n_slices", 1))
        extra_px = int(init_cfg.get("object_extra_px", 100))
        obj_h, obj_w = utils.get_suggested_object_size(positions_px, probe.shape[-2:], extra=extra_px)
        if object_method == "ones_noise":
            obj = np.ones((n_slices, obj_h, obj_w), dtype=np.complex64)
            obj = obj + (np.random.standard_normal(obj.shape) + 1j * np.random.standard_normal(obj.shape)).astype(
                np.complex64
            ) * 1e-2
        elif object_method == "random":
            torch.manual_seed(options.reconstructor_options.random_seed or 0)
            obj = utils.to_numpy(utils.generate_initial_object((n_slices, obj_h, obj_w), method="random"))
        else:
            raise ValueError(f"Unknown init.object_method={object_method!r} (expected ones_noise|random).")

    options.object_options.initial_guess = obj
    options.object_options.pixel_size_m = pixel_size_m

    # If the probe now has multiple OPR modes, generate weights unless user provided them.
    n_scan_points = int(patterns.shape[0])
    n_opr_modes = int(options.probe_options.initial_guess.shape[0])
    if n_opr_modes > 1 and options.opr_mode_weight_options.initial_weights is None:
        options.opr_mode_weight_options.initial_weights = utils.to_numpy(
            utils.generate_initial_opr_mode_weights(n_scan_points=n_scan_points, n_opr_modes=n_opr_modes)
        )

    # Minimal sanity prints
    print(f"Config: {cfg_path}")
    print(f"Output dir: {out_dir}")
    print(f"Patterns: shape={np.asarray(patterns).shape}, dtype={np.asarray(patterns).dtype}")
    print(f"Probe: shape={np.asarray(probe).shape}, dtype={np.asarray(probe).dtype}")
    print(f"Positions_px: shape={positions_px.shape}, dtype={positions_px.dtype}")
    print(f"Object init: shape={np.asarray(obj).shape}, dtype={np.asarray(obj).dtype}")
    print(f"pixel_size_m={pixel_size_m:g}, wavelength_m={wavelength_m:g}, z={free_space_propagation_distance_m}")
    print(f"options_class={options_class_name}")

    if args.dry_run:
        print("Dry run: exiting before reconstruction.")
        return 0

    with PtychographyTask(options) as task:
        task.run()

        # Save settings + outputs.
        (out_dir / "settings.json").write_text(
            json.dumps(task.get_options_as_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )

        obj_out = task.get_data_to_cpu("object", as_numpy=True)
        prb_out = task.get_data_to_cpu("probe", as_numpy=True)
        pos_out = task.get_data_to_cpu("probe_positions", as_numpy=True)
        wgt_out = task.get_data_to_cpu("opr_mode_weights", as_numpy=True)

        np.save(out_dir / "object.npy", obj_out)
        np.save(out_dir / "probe.npy", prb_out)
        np.save(out_dir / "probe_positions.npy", pos_out)
        np.save(out_dir / "opr_mode_weights.npy", wgt_out)

        # Loss history (if available)
        try:
            task.reconstructor.loss_tracker.to_csv(str(out_dir / "loss.csv"))
        except Exception as exc:  # pragma: no cover
            print(f"Warning: failed to save loss.csv: {exc}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

