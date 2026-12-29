"""Hard-car lists, one per map pool size: fail_cars_{num_maps}.npz."""

import os


def find_fail_cars(num_maps, path=None, data_dir=None):
    """Return the hard-car list for a pool of num_maps maps, or None if none is asked for.

    path (env.fail_cars_path) is a file, or a directory holding fail_cars_{num_maps}.npz.
    Without it, data_dir/fail_cars_{num_maps}.npz is used if it exists.
    """
    name = f"fail_cars_{int(num_maps)}.npz"
    if path:
        if os.path.isdir(path):
            path = os.path.join(path, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"No hard-car list for num_maps={num_maps}: {path}")
        return path
    if data_dir and os.path.isfile(os.path.join(data_dir, name)):
        return os.path.join(data_dir, name)
    return None
