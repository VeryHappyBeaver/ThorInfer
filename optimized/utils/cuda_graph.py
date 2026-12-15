"""Capture a stage after warming up its kernels on a side stream."""

import torch


def capture_cuda_graph(body, *, device):
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            body()
    current.wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = body()
    return graph, outputs
