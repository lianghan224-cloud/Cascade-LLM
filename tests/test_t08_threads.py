"""Bind each ticket independently. Background transfers and passive observers can use other threads."""
from copy import deepcopy
from unittest import TestCase

from tools.t08_cli_trace import _cli_trace
from tools.t08_timing_trace import _ticket_thread


def _row(event, thread=5, **fields):
    return dict(event=event, thread=thread, microbatch=1, **fields)


class ReceiptThreads(TestCase):
    def test_cli_non_input_stage_waits_for_activation(self):
        spec = dict(layer_counts=[1, 3, 2])
        rows = [_row(e) for e in ("rank_open", "rank_load", "connected", "stage_start", "activation_recv")]
        rows.extend([_row("tap", 7, point="weight_h2d_begin"), _row("tap", 7, point="weight_h2d_end"),
                     _row("tap", point="weight_wait"), _row("gemm"), _row("attention_route"),
                     _row("attention_group"), _row("fusion"), _row("precision"), _row("stage_done"),
                     _row("local_dispatch", 8), _row("local_transfer", 9)])
        self.assertEqual(list(_cli_trace(rows, spec, 1)), rows)
        for i in (4, 7, 8, 9, 10, 11, 12):
            bad = deepcopy(rows)
            bad[i]["thread"] += 1
            with self.subTest(event=bad[i]["event"]), self.assertRaises(ValueError):
                list(_cli_trace(bad, spec, 1))
        bad = deepcopy(rows)
        bad.insert(8, bad.pop(4))
        with self.assertRaisesRegex(ValueError, "ticket input"):
            list(_cli_trace(bad, spec, 1))

    def test_cli_first_stage_input_is_not_reused(self):
        spec = dict(layer_counts=[4])
        rows = [_row(e) for e in ("rank_open", "rank_load", "stage_start", "inputs", "gemm", "stage_done")]
        rows.append(_row("cancel_inflight", 8))
        self.assertEqual(list(_cli_trace(rows, spec, 0)), rows)
        with self.assertRaisesRegex(ValueError, "ticket input"):
            list(_cli_trace(rows + [_row("stage_start"), _row("gemm")], spec, 0))

    def test_timed_multiplexed_client_and_local_stage(self):
        for worker in (17, 19):
            for rank, wire, names in ((0, True, ("stage_start", "activation_send", "ack", "commit")),
                                      (1, False, ("stage_start", "activation_recv", "candidate_ready"))):
                events = [_row(e, worker) for e in names]
                self.assertIsNone(_ticket_thread(events, rank, 2, wire, 5, None))
                events[-1]["thread"] = 5
                with self.assertRaises(ValueError):
                    _ticket_thread(events, rank, 2, wire, 5, None)

    def test_timed_middle_sender_is_separate_and_reused(self):
        events = [_row("transfer_complete", direction="recv"), _row("stage_start"), _row("activation_recv"),
                  _row("stage_done"), _row("last_consume"), _row("activation_send"), _row("middle_forward_posted"),
                  _row("transfer_complete", 11, direction="forward"), _row("transfer_complete", 11, direction="reply")]
        for prior in (None, 11):
            self.assertEqual(_ticket_thread(events, 1, 3, True, 5, prior), 11)
        for worker, prior in ((6, None), (5, 13), (11, None)):
            with self.assertRaises(ValueError):
                _ticket_thread(events, 1, 3, True, worker, prior)
        for i in range(len(events)):
            bad = deepcopy(events)
            bad[i]["thread"] = 5 if i >= 7 else 11
            with self.subTest(index=i), self.assertRaises(ValueError):
                _ticket_thread(bad, 1, 3, True, 5, None)


def _driver_packet():
    from tools.t08_event_fields import activation_fields
    from tools.t08_timing_trace import _ticket

    opened = dict(limits=dict(max_batch_size=3, top_k=1, max_work_item_tokens=8, prefill_chunk_tokens=5),
                  layer_start=0, layer_stop=2)
    commit = dict(step=0, microbatch=0, ids=[3], epochs=[1], phase="prefill", starts=[0], lengths=[2],
                  input_end_rows=[1], valid_rows=[1], head_rows=[1], delivered_rows=[1], tokens=[7], cancelled=[])
    ticket = _ticket(commit, opened["limits"])
    job, stops, signature = ticket
    reply = dict(step=0, microbatch=0, work=signature, kv_lengths=stops, consumed=True)
    final = dict(reply, ids=[3], shape=[1, 1], dtypes=["torch.float32", "torch.int64"], outcome="candidates")
    events = [
        dict(event="stage_start", **job),
        dict(event="stage_done", **job, layer_start=0, layer_stop=2, kv_lengths=stops, logits_file=None),
        dict(event="activation_send", **activation_fields(job, 12, 0, "send")),
        dict(event="forward_posted", step=0, reserved_replies=2, reserved_reply_bytes=128, reserved_return_bytes=12),
        dict(event="inflight", step=0),
        dict(event="ack", source_rank=1, reply=reply),
        dict(event="ack", source_rank=2, reply=final),
        dict(event="transfer_complete", direction="forward"),
        dict(event="result", ids=[3], outcome="candidates"),
        dict(event="commit", **commit),
        dict(event="token", id=3, epoch=1, position=1, token=7, next_input=7),
        dict(event="last_consume", source="candidates"),
    ]
    return [dict(e, thread=5, microbatch=0) for e in events], ticket, opened


class DriverAcks(TestCase):
    def test_rank_order_in_one_three_stage_ticket(self):
        from types import SimpleNamespace
        from tools.t08_cli_trace import _packets
        from tools.t08_timing_trace import _packet

        events, ticket, opened = _driver_packet()

        def cli(rows):
            rank = SimpleNamespace(index=0, timeline=rows, jobs=[dict(delivered=[1])])
            _packets(rank, 3, False)

        def timed(rows):
            _packet(rows, ticket, 0, 3, True, opened, 64, {"width": 12}, "cpu")

        reversed_acks = deepcopy(events)
        reversed_acks[5], reversed_acks[6] = reversed_acks[6], reversed_acks[5]
        wrong_direction = deepcopy(events)
        wrong_direction[7]["direction"] = "reply"
        disguised = deepcopy(events)
        disguised[8] = dict(disguised[8], event="transfer_complete", direction="result")
        for check in (cli, timed):
            check(events)
            for bad in (reversed_acks, wrong_direction, disguised):
                with self.subTest(channel=check.__name__, event=bad[7]), self.assertRaises(ValueError):
                    check(bad)
