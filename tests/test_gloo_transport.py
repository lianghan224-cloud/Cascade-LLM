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
from layer_streaming.tensor_parallel import (
    TensorParallelShard, tensor_parallel_linear_gloo,
)
from layer_streaming.expert_parallel import (
    dispatch_expert_parallel, execute_expert_parallel_gloo,
)
from layer_streaming.moe import RoutingResult
from layer_streaming.pipeline_batch import run_two_rank_gloo_batch


def _rank_worker(rank, init_file, result_queue):
    try:
        dist.init_process_group(
            "gloo", init_method="file://" + init_file, rank=rank,
            world_size=2, timeout=timedelta(seconds=10),
        )
        edge = CrossNodeEdge("pp", 0, 1, "node-a", "node-b")
        transport = GlooActivationTransport((edge,))
        if rank == 0:
            dist.send(torch.tensor([0, 0, 0, 1, 4097, 2, 4, 1, 0, 0],
                                   dtype=torch.int64), dst=1)
            rejected = torch.empty(1, dtype=torch.int64)
            dist.recv(rejected, src=1)
            if rejected.item() != 0:
                raise AssertionError("oversized ID header was accepted")
            with unittest.TestCase().assertRaisesRegex(ValueError, "invalid"):
                transport.send(edge, ActivationMessage(
                    0, 0, 0, (1,), torch.empty(1, 2_200_000, dtype=torch.float32),
                ))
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
            packed = pack_pipeline_handoff(DecodeState(
                torch.arange(20.).reshape(1, 5, 4),
                torch.tensor([[0, 1, 2, 0, 1]]),
                torch.tensor([2, 4]),
            ), (4, 7))
            send_pipeline_handoff(transport, edge, packed, step=1, microbatch=1)
            transport.send(edge, ActivationMessage(
                2, 0, transport.next_send[edge], (4, 7),
                torch.ones(1, 256, 4096, dtype=torch.bfloat16), packed=True,
            ))
            local_result = "sent"
        else:
            with unittest.TestCase().assertRaisesRegex(ValueError, "byte budget"):
                transport.receive(edge, step=0, microbatch=0)
            empty = transport.receive(edge, step=0, microbatch=0)
            full = transport.receive(edge, step=0, microbatch=1)
            handoff = receive_pipeline_handoff(transport, edge, step=1, microbatch=0)
            state = unpack_pipeline_handoff(handoff, (4, 7))
            packed = receive_pipeline_handoff(transport, edge, step=1, microbatch=1)
            packed_state = unpack_pipeline_handoff(packed, (4, 7))
            large = transport.receive(edge, step=2, microbatch=0)
            if large.payload.shape != (1, 256, 4096) or large.request_ids != (4, 7):
                raise AssertionError("packed 4096 hidden prefill changed")
            local_result = (
                empty.payload.shape, full.request_ids, full.payload.sum().item(),
                tuple(state.position_ids.shape), state.position_ids[1].tolist(),
                tuple(packed_state.hidden_states.shape),
                packed_state.output_positions.tolist(),
            )
        hidden = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        weight = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 10
        for axis in (0, 1):
            start, stop = rank * 2, (rank + 1) * 2
            shard = TensorParallelShard("linear.weight", rank, axis, start, stop)
            local_weight = weight[start:stop] if axis == 0 else weight[:, start:stop]
            actual = tensor_parallel_linear_gloo(hidden, local_weight, shard)
            torch.testing.assert_close(actual, torch.nn.functional.linear(hidden, weight))
        work = None
        if rank == 0:
            # Experts 0 and 2 are local; expert 1 keeps one real remote assignment.
            routing = RoutingResult(
                torch.tensor([[0, 1], [0, 2], [0, 2]], dtype=torch.long),
                torch.tensor([[0.5, 0.5], [0.25, 0.75], [0.4, 0.6]]),
            )
            work = dispatch_expert_parallel(
                routing, torch.tensor([[1., 2.], [3., 4.], [5., 6.]]), (0, 1, 0),
            )
            if work.split_sizes != (5, 1):
                raise AssertionError(work.split_sizes)
        combined = execute_expert_parallel_gloo(
            work, lambda local_rank, values, experts: values * (experts[:, None] + 1),
        )
        if rank == 0:
            torch.testing.assert_close(
                combined, torch.tensor([[1.5, 3.], [7.5, 10.], [11., 13.2]]),
            )
        empty_remote = None
        if rank == 0:
            empty_remote = dispatch_expert_parallel(
                RoutingResult(torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1)),
                torch.tensor([[2., 3.]]), (0, 1, 0),
            )
            if empty_remote.split_sizes != (1, 0):
                raise AssertionError(empty_remote.split_sizes)
        result = execute_expert_parallel_gloo(
            empty_remote,
            lambda local_rank, values, experts: values * (experts[:, None] + 1),
        )
        if rank == 0:
            torch.testing.assert_close(result, torch.tensor([[2., 3.]]))
        def fail_remote(local_rank, values, experts):
            if local_rank == 1:
                raise RuntimeError("expert broke")
            return values

        try:
            execute_expert_parallel_gloo(work, fail_remote)
        except RuntimeError as error:
            expected = "remote ranks failed" if rank == 0 else "expert broke"
            if expected not in str(error):
                raise
        else:
            raise AssertionError("EP remote failure was not propagated")
        retry = execute_expert_parallel_gloo(
            work, lambda local_rank, values, experts: values * (experts[:, None] + 1),
        )
        if rank == 0:
            torch.testing.assert_close(retry, torch.tensor([[1.5, 3.], [7.5, 10.], [11., 13.2]]))
        return_edge = CrossNodeEdge("pp_result", 1, 0, "node-b", "node-a")
        batch_transport = GlooActivationTransport((edge, return_edge))
        activations = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
        transfer_log = []
        output = run_two_rank_gloo_batch(
            batch_transport, edge, return_edge,
            (lambda values, **kwargs: values + 1) if rank == 0
            else (lambda values, **kwargs: values * 2),
            activations if rank == 0 else None,
            microbatch_size=2, step=3,
            request_ids=(10, 11, 12, 13) if rank == 0 else (),
            transfer_log=transfer_log if rank == 0 else None,
        )
        if rank == 0:
            torch.testing.assert_close(output, (activations + 1) * 2)
            if [(item.step, item.microbatch, item.request_ids,
                 item.forward_payload_bytes, item.return_payload_bytes)
                    for item in transfer_log] != [
                        (3, 0, (10, 11), 48, 48),
                        (3, 1, (12, 13), 48, 48),
                    ]:
                raise AssertionError(transfer_log)
        empty = run_two_rank_gloo_batch(
            batch_transport, edge, return_edge,
            lambda values, **kwargs: values,
            activations[:0] if rank == 0 else None,
            microbatch_size=2, step=4,
        )
        if rank == 0:
            self_shape = tuple(empty.shape)
            if self_shape != (0, 2, 3):
                raise AssertionError(self_shape)
        def fail_second_rank(values, **kwargs):
            if rank == 1:
                raise RuntimeError("stage broke")
            return values

        try:
            run_two_rank_gloo_batch(
                batch_transport, edge, return_edge, fail_second_rank,
                activations[:1] if rank == 0 else None,
                microbatch_size=1, step=5,
                request_ids=(20,) if rank == 0 else (),
            )
        except RuntimeError as error:
            expected = "PP remote stage failed" if rank == 0 else "stage broke"
            if expected not in str(error):
                raise
        else:
            raise AssertionError("PP remote failure was not propagated")
        retry = run_two_rank_gloo_batch(
            batch_transport, edge, return_edge,
            lambda values, **kwargs: values + 1,
            activations[:1] if rank == 0 else None,
            microbatch_size=1, step=6,
            request_ids=(20,) if rank == 0 else (),
        )
        if rank == 0:
            torch.testing.assert_close(retry, activations[:1] + 2)
        def fail_first_rank(values, **kwargs):
            if rank == 0:
                raise RuntimeError("local stage broke")
            return values

        if rank == 0:
            try:
                run_two_rank_gloo_batch(
                    batch_transport, edge, return_edge, fail_first_rank,
                    activations[:1], microbatch_size=1, step=7,
                    request_ids=(21,),
                )
            except RuntimeError as error:
                if "local stage broke" not in str(error):
                    raise
            else:
                raise AssertionError("PP local failure was not preserved")
        else:
            run_two_rank_gloo_batch(
                batch_transport, edge, return_edge, fail_first_rank,
                None, microbatch_size=1, step=7,
            )
        retry = run_two_rank_gloo_batch(
            batch_transport, edge, return_edge,
            lambda values, **kwargs: values + 1,
            activations[:1] if rank == 0 else None,
            microbatch_size=1, step=8,
            request_ids=(21,) if rank == 0 else (),
        )
        if rank == 0:
            torch.testing.assert_close(retry, activations[:1] + 2)
        result_queue.put((rank, local_result))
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
                (1, 5, 4), [2, 4],
            ))


if __name__ == "__main__":
    unittest.main()
