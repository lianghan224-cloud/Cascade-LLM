import io
import unittest
from unittest.mock import patch
from tools.practical_campaign import inspect_card
from tools.practical_slurm import allocation


class Allocation(unittest.TestCase):
    def test_scheduler_required(self):
        env=dict(SLURM_JOB_ID="123",SLURM_JOB_GPUS="5",CUDA_VISIBLE_DEVICES="0")
        self.assertEqual(allocation(env),("123","5"))
        for key,val in [("SLURM_JOB_ID",""),("SLURM_JOB_GPUS","3,4"),("SLURM_STEP_GPUS","4"),
                        ("CUDA_VISIBLE_DEVICES","0,5"),("NVIDIA_VISIBLE_DEVICES","void")]:
            with self.assertRaises(ValueError):
                allocation(dict(env,**{key:val}))

    def test_contention_and_pressure(self):
        gpu=["gpu","5","24500","24576","0"]
        for i,replacement in enumerate(("other","2","2047","65536","1")):
            bad=gpu.copy()
            bad[i]=replacement
            with patch("tools.practical_campaign.query",side_effect=[[bad],[]]), self.assertRaises(ValueError):
                inspect_card("gpu","5",io.StringIO())
        with patch("tools.practical_campaign.query",side_effect=[[gpu],[["gpu","31","50"]]]), \
             patch("os.getpgid",return_value=17), self.assertRaises(ValueError):
            inspect_card("gpu","5",io.StringIO(),group=23)
        with patch("tools.practical_campaign.query",side_effect=[[gpu],[]]):
            inspect_card("gpu","5",io.StringIO())
