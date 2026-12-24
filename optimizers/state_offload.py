"""Keeps optimizer state in pinned CPU memory, and copies it to the GPU and back in parallel with the computation."""

from collections import deque

import torch


# More would only use more GPU memory: the CPU launches copies much faster than they run.
MAX_PENDING_STORES = 2


def to_pinned_cpu(tensor):
    return tensor.to('cpu').contiguous().pin_memory()


class _Load:
    def __init__(self, tensors, event):
        self.tensors = tensors
        self.event = event


class StateOffloader:
    """
    Usage, on the current stream:
        load = offloader.start_load(cpu_tensors)    # start the next one before computing with this one
        gpu_tensors = offloader.finish_load(load)
        ... compute in place ...
        offloader.start_store(gpu_tensors, cpu_tensors)
        offloader.synchronize()                     # at the end: only after this, cpu_tensors have their new values
    """

    def __init__(self, device):
        self.device = device
        # PCIe can copy in both directions at the same time, but one stream only does one thing at a time.
        self.load_stream = torch.cuda.Stream(device)
        self.store_stream = torch.cuda.Stream(device)
        self.pending_stores = deque()

    def start_load(self, cpu_tensors):
        with torch.cuda.stream(self.load_stream):
            tensors = [t.to(self.device, non_blocking=True) for t in cpu_tensors]
        return _Load(tensors, self.load_stream.record_event())

    def finish_load(self, load):
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(load.event)
        for t in load.tensors:
            t.record_stream(stream)
        return load.tensors

    def start_store(self, gpu_tensors, cpu_tensors):
        self.store_stream.wait_event(torch.cuda.current_stream(self.device).record_event())
        with torch.cuda.stream(self.store_stream):
            for gpu_tensor, cpu_tensor in zip(gpu_tensors, cpu_tensors, strict=True):
                cpu_tensor.copy_(gpu_tensor, non_blocking=True)
                gpu_tensor.record_stream(self.store_stream)
        self.pending_stores.append(self.store_stream.record_event())
        if len(self.pending_stores) > MAX_PENDING_STORES:
            self.pending_stores.popleft().synchronize()

    def synchronize(self):
        while self.pending_stores:
            self.pending_stores.popleft().synchronize()
