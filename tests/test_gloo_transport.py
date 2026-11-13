"""Two CPU ranks exercise the real point-to-point message framing."""

from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.distributed as dist

from layer_streaming.cross_node import (
    ActivationMessage, CrossNodeEdge, GlooActivationTransport,
)
from layer_streaming.llama31 import DecodeState
from layer_streaming.parallel_topology import (
    pack_pipeline_handoff, receive_pipeline_handoff, send_pipeline_handoff,
    unpack_pipeline_handoff,
)


def _rank_worker(rank, init_file, result_queue):
    try:
        dist.init_process_group(
            "gloo", init_method="file://" + init_file, rank=rank,
            world_size=2, timeout=timedelta(seconds=10),
        )
        edge = CrossNodeEdge("pp", 0, 1, "node-a", "node-b")
        transport = GlooActivationTransport((edge,))
        if rank == 0:
            transport.send(edge, ActivationMessage(
                0, 0, 0, (), torch.empty(0, 4),
            ))
            transport.send(edge, ActivationMessage(
                0, 1, 1, (4, 7), torch.arange(16, dtype=torch.float32).reshape(2, 2, 4),
            ))
            handoff = pack_pipeline_handoff(DecodeState(
                torch.ones(2, 3, 4), torch.tensor([[5, 6, 7]]),
            ), (4, 7))
            send_pipeline_handoff(transport, edge, handoff, step=1, microbatch=0)
            result_queue.put((rank, "sent"))
        else:
            empty = transport.receive(edge, step=0, microbatch=0)
            full = transport.receive(edge, step=0, microbatch=1)
            handoff = receive_pipeline_handoff(transport, edge, step=1, microbatch=0)
            state = unpack_pipeline_handoff(handoff, (4, 7))
            result_queue.put((rank, (
                empty.payload.shape, full.request_ids, full.payload.sum().item(),
                tuple(state.position_ids.shape), state.position_ids[1].tolist(),
            )))
    except Exception as error:
        result_queue.put((rank, repr(error)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class GlooTransportTest(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "CPU Gloo unavailable")
    def test_two_rank_empty_and_nonempty_activation(self):
        context = get_context("spawn")
        with TemporaryDirectory() as directory:
            queue = context.Queue()
            init_file = str(Path(directory) / "init")
            ranks = [context.Process(target=_rank_worker, args=(rank, init_file, queue))
                     for rank in (0, 1)]
            for process in ranks:
                process.start()
            for process in ranks:
                process.join(timeout=15)
            for process in ranks:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
            self.assertEqual([process.exitcode for process in ranks], [0, 0])
            results = dict(queue.get(timeout=1) for _ in ranks)
            self.assertEqual(results[0], "sent")
            self.assertEqual(results[1], (
                torch.Size([0, 4]), (4, 7), 120.0, (2, 3), [5, 6, 7],
            ))


if __name__ == "__main__":
    unittest.main()
