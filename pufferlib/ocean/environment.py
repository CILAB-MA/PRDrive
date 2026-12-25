import importlib

import pufferlib

MAKE_FUNCTIONS = {
    "drive": "Drive",
}


def env_creator(name="puffer_drive", *args, **kwargs):
    env = name.removeprefix("puffer_")
    if env == name or env not in MAKE_FUNCTIONS:
        raise pufferlib.APIUsageError(f"Invalid environment name: {name}")

    module = importlib.import_module(f"pufferlib.ocean.{env}.{env}")
    return getattr(module, MAKE_FUNCTIONS[env])
