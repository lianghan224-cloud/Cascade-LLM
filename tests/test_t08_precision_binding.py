"""Synthetic protocol fixtures use no CUDA, worker launch or lease."""
from copy import deepcopy
from unittest import TestCase

from layer_streaming.execution_precision import contract, verify_observations
from tools.practical_device import RUNTIME_ENV
from tools.t08_precision import check_logs


def sample(index, pid, workers):
    policy = contract()
    env = {name: RUNTIME_ENV.get(name) for name in policy["env"]}
    obs = dict(policy["required"], pid=pid, thread=pid, env=env,
               cuda_autocast_dtype="torch.float16", cudnn_sdp=False)
    card = {k: obs[k] for k in ("tf32_matmul", "tf32_cudnn", "bf16_reduced",
                                "flash_sdp", "math_sdp", "efficient_sdp")}
    base = dict(pid=pid, rank=index, session="synthetic")
    log = [dict(base, thread=pid, event="rank_open", logical_device=f"cuda:{index}",
                local_device="cuda:0", precision=obs["operands"])]
    for i, worker in enumerate(workers):
        stage = dict(base, thread=worker, microbatch=i)
        log.append(dict(stage, event="stage_start"))
        log.append(dict(stage, thread=worker+10, event="transfer_complete", direction="reply"))
        log.append(dict(stage, event="precision", precision=dict(deepcopy(obs),thread=worker)))
        log.append(dict(stage, event="stage_done"))
        if not index:
            log.append(dict(stage, event="inflight"))
    return log, dict(policy=obs, card=card)


class PrecisionBinding(TestCase):
    def test_service_and_local_sibling(self):
        work = dict(device="cuda", local=True, session="synthetic", http={}, layer_counts=[1,3])
        first, launch = sample(0, 10, [11,11,17])
        second, _ = sample(1, 10, [11,11,17])
        check_logs([first, second], work, launches=[launch])
        check_logs([first, second], work)
        stale, _ = sample(1, 10, [11,11,15])
        with self.assertRaisesRegex(ValueError, "local cuts"):
            check_logs([first, stale], work)
        for row in second:
            if row["event"] == "precision":
                row["precision"]["env"]["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        with self.assertRaisesRegex(ValueError, "local cuts"):
            check_logs([first,second], work)
        with self.assertRaisesRegex(ValueError, "launch"):
            check_logs([first,second], work, launches=[launch])
        with self.assertRaisesRegex(ValueError, "missing rank"):
            check_logs([first,second], work, launches=[launch,launch])

    def test_three_stage_workers(self):
        work = dict(device="cuda", session="synthetic", http={}, layer_counts=[2,3,1])
        logs, launches = zip(sample(0,10,[13,13]), sample(1,20,[20,20]), sample(2,30,[30,30]))
        check_logs(logs, work, launches=launches)
        with self.assertRaises(ValueError):
            check_logs(logs, work, launches=launches[::-1])
        for bad in ("thread", "pid", "local_device", "logical_device", "session", "rank"):
            rows = deepcopy(logs)
            rows[1][0][bad] = rows[0][0][bad] if bad not in ("session", "local_device") else "wrong"
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_logs(rows, work, launches=launches)
        other,_ = sample(1,20,[40,40])
        with self.assertRaisesRegex(ValueError, "stage worker"):
            check_logs([logs[0],other,logs[2]],work,launches=launches)

    def test_stage_and_inner_sample_cannot_drift_together(self):
        work = dict(device="cuda", session="synthetic", layer_counts=[2])
        rows, launch = sample(0, 10, [10,10])
        check_logs([rows],work,launches=[launch])
        for event in ("stage_start", "precision", "stage_done", "inflight"):
            edited = deepcopy(rows)
            target = next(r for r in edited if r["event"] == event)
            target["thread"] += 1
            if event == "precision":
                target["precision"]["thread"] = target["thread"]
            with self.subTest(event=event), self.assertRaises(ValueError):
                check_logs([edited], work, launches=[launch])
        edited = deepcopy(rows)
        obs = [r for r in edited if r["event"] == "precision"]
        for r in obs:
            r["precision"]["env"]["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        # A standalone uniform observation cannot distinguish another legal
        # configuration. The separate launch records do distinguish it.
        verify_observations(obs,None,pid=10)
        with self.assertRaisesRegex(ValueError, "launch"):
            check_logs([edited],work,launches=[launch])
        launch["policy"]["env"]["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        check_logs([edited],work,launches=[launch])
        for r in obs:
            r["precision"]["env"]["OMP_NUM_THREADS"] = "3"
        launch["policy"]["env"]["OMP_NUM_THREADS"] = "3"
        with self.assertRaisesRegex(ValueError, "runtime environment"):
            check_logs([edited],work,launches=[launch])
