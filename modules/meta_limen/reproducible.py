"""
Same seed, same numbers.
"""

from contextlib import contextmanager

import torch


@contextmanager
def single_thread():
    """
    Compute on one CPU thread, then restore the previous setting.

    With several threads, floating-point sums are not always added in the same
    order: two runs with the same seed drift apart. The tensors of MetaLIMEN
    are too small to gain anything from more threads.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
