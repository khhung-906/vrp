import collections.abc
import os
import sys
import types

from absl import logging as absl_logging

# robosuite 1.4.1 imports Iterable from collections, which Python 3.10 removed.
collections.Iterable = collections.abc.Iterable

# Without a macros_private module, robosuite and robomimic warn in every process; their defaults are used.
for _name in ("robosuite.macros_private", "robomimic.macros_private"):
    sys.modules.setdefault(_name, types.ModuleType(_name))

# absl's default verbosity puts the root logger at INFO: orbax, jax and egl_probe would log every step.
absl_logging.set_verbosity(absl_logging.WARNING)

# wandb's service subprocess can take >30 s to start on a busy NFS node; read at wandb.init.
os.environ.setdefault("WANDB__SERVICE_WAIT", "300")
