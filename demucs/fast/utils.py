# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Small helpers shared by the fast inference path (no Triton import at module level)."""
import os


def triton_cache_dir() -> str:
    """The directory Triton uses for its kernel cache: TRITON_CACHE_DIR if set, else Triton's
    default (``$TRITON_HOME/.triton/cache``, ``~/.triton/cache`` without TRITON_HOME)."""
    try:
        from triton import knobs  # type: ignore  # Triton >= 3.4
        d = knobs.cache.dir
        if d:
            return str(d)
    except Exception:
        pass
    d = os.environ.get('TRITON_CACHE_DIR')
    if d:
        return d
    home = os.environ.get('TRITON_HOME', os.path.expanduser('~'))
    return os.path.join(home, '.triton', 'cache')
