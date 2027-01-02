"""Synthetic Slurm transcripts. No scheduler or GPU device is contacted."""

from pathlib import Path
import stat
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import practical_slurm as slurm
from tools.practical_campaign import query
from tools.practical_device import cards

UID = "GPU-11111111-2222-3333-4444-555555555555"


def xml(minor, uid, bus):
    return (f"<gpu><uuid>{uid}</uuid><minor_number>{minor}</minor_number>"
            f"<product_name>NVIDIA GeForce RTX 3090</product_name>"
            f"<pci><pci_bus_id>{bus}</pci_bus_id></pci></gpu>")


HOST = "render-7"
SITE = dict(partition="graphics", gres_type="a40", gres_minors=[8, 3, 11, 7, 6, 10, 9, 5])
ENV = dict(SLURM_JOB_ID="17", SLURM_JOB_GPUS="7", SLURM_STEP_GPUS="7",
           CUDA_VISIBLE_DEVICES="0", SLURM_JOB_PARTITION="graphics")
JOB = """JobId=17 JobName=unit-test
   UserId=fixture(12345) GroupId=users(123) Account=lab
   JobState=RUNNING Reason=None
   Partition=graphics NumNodes=1 NodeList=render-7
     Nodes=render-7 CPU_IDs=10-11 Mem=0 GRES=gpu:a40:1(IDX:7)
"""
OTHER = """JobId=29 JobName=other
   UserId=someone(777) Account=shared
   Partition=general NodeList=render-7 NumNodes=1 JobState=RUNNING
     Nodes=render-7 CPU_IDs=16-31,48-63 Mem=0 GRES=gpu:a40:4(IDX:4-7)
"""
EMPTY = "No reservations in the system\n"


class SlurmGuard(unittest.TestCase):
    def setUp(self):
        self.inventory = {str(n):dict(minor=str(n),uuid=f"fixture-{n}",pci=str(n),name="GPU")
                          for n in SITE["gres_minors"] + [13]}
        self.jobs = {"17":JOB, "29":OTHER}
        self.queue = "29|RUNNING\n"
        self.pid_table = "PID JOBID STEPID LOCALID GLOBALID\n301 29 batch - -\n302 29 batch - -\n"
        self.reservations = EMPTY
        self.node = "NodeName=render-7 State=MIXED AllocTRES=cpu=64,gres/gpu=4"
        self.mode, self.offset = stat.S_IFCHR, 0
        self.devices = []

        def device_stat(path):
            self.devices.append(str(path))
            return SimpleNamespace(st_mode=self.mode,
                                   st_rdev=int(path.name.removeprefix("nvidia"))+self.offset)

        for mock in (
            patch.object(Path, "stat", new=device_stat),
            patch.object(slurm.os, "getuid", create=True, return_value=12345),
            patch.object(slurm.os, "minor", create=True, side_effect=lambda n:n),
            patch.object(subprocess, "check_output", side_effect=self.transcript),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def transcript(self, args, *, text, timeout, stderr):
        self.assertTrue(text and 0 < timeout < 30)
        if args[:4] == ["scontrol","show","job","-d"]:
            return self.jobs[args[4]]
        if args == ["scontrol","listpids"]:
            return self.pid_table
        if args == ["scontrol","show","reservation","-o"]:
            return self.reservations
        if args == ["scontrol","show","node",HOST,"-o"]:
            return self.node
        if args == ["scontrol","show","hostnames","west[1-2]"]:
            return "west1\nwest2\n"
        if args[0]=="squeue":
            self.assertIn("--all",args)
            self.assertIn("--nodelist="+HOST,args)
            self.assertIn("--states=all",args)
            return self.queue
        self.fail("unexpected command "+str(args))

    def test_uuid_bound_to_minor_not_display_index(self):
        first = xml("5", UID, "0000:01:00.0")
        second = xml("0", UID[:-1]+"6", "0000:03:00.0")
        devices = cards("<nvidia_smi_log>"+first+second+"</nvidia_smi_log>")
        self.assertEqual(devices["5"]["uuid"], UID)
        for other in (second.replace(">0<",">5<"),xml("0", UID,"0000:03:00.0"),second.replace(">0000:03:00.0<",">0000:01:00.0<")):
            with self.assertRaisesRegex(ValueError,"ambiguous"):
                cards("<root>"+first+other+"</root>")

    def test_driver_without_minor_csv_field(self):
        with patch("subprocess.check_output",side_effect=[
                "<root>"+xml("5",UID,"0000:01:00.0")+"</root>",UID+", 23500, 24576, 0\n"]) as command:
            self.assertEqual(query("gpu","uuid,minor_number,memory.free,memory.total,utilization.gpu",UID),
                             [[UID,"5","23500","24576","0"]])
            self.assertNotIn("minor_number",str(command.call_args_list))
        with patch("subprocess.check_output",return_value="<root>"+xml("5",UID,"0000:01:00.0")+"</root>"):
            with self.assertRaisesRegex(ValueError,"identity"):
                query("gpu","uuid,minor_number,memory.free,memory.total,utilization.gpu",UID[:-1]+"6")

    def test_single_owned_running_assignment_only(self):
        site = dict(SITE,node=HOST,account="lab")
        for visible in ("0","7"):
            env = dict(ENV,CUDA_VISIBLE_DEVICES=visible)
            got = slurm.assigned(env,site,self.inventory,HOST)
            self.assertEqual((got["job"],got["step_gpu"],got["minor"]),("17","7","5"))
            self.assertEqual((got["partition"],got["node"],got["account"]),("graphics",HOST,"lab"))
            self.assertEqual(got["gres"],"gpu:a40:1(IDX:7)")
            self.assertEqual(got["uuid"],"fixture-5")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"],visible)
        self.assertEqual(Path(self.devices[-1]).name,"nvidia5")
        self.mode = stat.S_IFREG
        with self.assertRaisesRegex(ValueError,"device file"):
            slurm.assigned(ENV,site,self.inventory,HOST)
        self.mode, self.offset = stat.S_IFCHR, 1
        with self.assertRaisesRegex(ValueError,"device file"):
            slurm.assigned(ENV,site,self.inventory,HOST)

    def test_wrong_assignment_or_visibility_is_rejected(self):
        for old, new in (("17","18"),("12345","12346"),("RUNNING","PENDING"),
                         ("IDX:7","IDX:0"),("IDX:7","IDX:7-8"),("NumNodes=1","NumNodes=2"),
                         ("Partition=graphics","Partition=cpu"),(HOST,"different"),("a40","other"),
                         ("Account=lab","Account=wrong"),("GRES=","GRES=gpu:1 GRES="),
                         ("JobState=","JobState=RUNNING JobState=")):
            with self.subTest(field=old), self.assertRaises(ValueError):
                self.jobs["17"] = JOB.replace(old,new)
                slurm.assigned(ENV,dict(SITE,account="lab"),self.inventory,HOST)
        self.jobs["17"] = JOB
        for change in (dict(SLURM_JOB_GPUS="7,6"),dict(SLURM_STEP_GPUS="6"),
                       dict(CUDA_VISIBLE_DEVICES="5"),dict(CUDA_VISIBLE_DEVICES="0,7"),
                       dict(NVIDIA_VISIBLE_DEVICES="void"),dict(SLURM_JOB_PARTITION="other"),
                       dict(SLURM_JOB_ACCOUNT="wrong"),dict(SLURM_JOB_ID="17;bad")):
            with self.subTest(env=change), self.assertRaises(ValueError):
                slurm.assigned(dict(ENV,**change),SITE,self.inventory,HOST)
        for change in (dict(node="different"),dict(gres_minors=[5,5]),
                       dict(gres_minors=[None]),dict(gres_minors=[5]),dict(gres_conf="also.conf")):
            with self.subTest(site=change), self.assertRaises(ValueError):
                slurm.assigned(ENV,dict(SITE,**change),self.inventory,HOST)

    def test_explicit_or_discovered_gres_file_never_guesses_order(self):
        site = dict(partition="graphics",gres_type="a40")
        text = """# Declared GPU file order
NodeName=west[1-2] Name=gpu Type=other File=/dev/nvidia0
Name=gpu Type=a40 File=/dev/nvidia[3,7-11] Count=6
NodeName=render-7 Name=gpu Type=a40 File=/dev/nvidia6
Name=gpu Type=a40 File=/dev/nvidia5 # last device
"""
        with patch.object(Path,"read_text",autospec=True,return_value=text) as read:
            for env, config in ((dict(ENV,SLURM_CONF="/config/slurm.conf"),site),
                                (ENV,dict(site,gres_conf="/config/gres.conf"))):
                self.assertEqual(slurm.assigned(env,config,self.inventory,HOST)["minor"],"5")
                self.assertEqual(read.call_args.args[0],Path("/config/gres.conf"))
            for bad in ("AutoDetect=nvml",text.replace("nvidia5","nvidia6"),
                        text.replace("Count=6","Count=5"),text.replace("Type=a40","Type=other"),
                        text.replace("7-11","11-7"),text.replace("nvidia5","nvidia*")):
                read.return_value = bad
                with self.assertRaises(ValueError):
                    slurm.assigned(ENV,config,self.inventory,HOST)
        with self.assertRaisesRegex(ValueError,"gres_conf or ordered gres_minors"):
            slurm.assigned(ENV,site,self.inventory,HOST)

    def test_direct_excludes_all_partitions_and_unmanaged_devices(self):
        self.assertEqual(slurm.blocked_minors(SITE,self.inventory,HOST),{"6","10","9","5","13"})
        self.jobs["29"] = OTHER.replace("4-7","4,5-6,7")
        self.node = self.node.replace("MIXED","ALLOCATED")
        self.reservations = "ReservationName=other Nodes=west[1-2] State=ACTIVE"
        self.assertEqual(slurm.blocked_minors(SITE,self.inventory,HOST),{"6","10","9","5","13"})
        self.jobs["17"] = JOB.replace("IDX:7","IDX:0")
        self.queue += "17|RUNNING\n"
        self.node = self.node.replace("gpu=4","gpu=5,gres/gpu:a40=5")
        self.assertEqual(slurm.blocked_minors(SITE,self.inventory,HOST),{"8","6","10","9","5","13"})
        self.queue = ""
        self.node = "NodeName=render-7 State=IDLE AllocTRES="
        self.assertEqual(slurm.blocked_minors(SITE,self.inventory,HOST),{"13"})

    def test_unclear_queue_or_reservations_blocks_whole_node(self):
        def blocked():
            self.assertEqual(slurm.blocked_minors(SITE,self.inventory,HOST),set(self.inventory))
        for text in ("", "unknown", "ReservationName=test Nodes=ALL",
                     "ReservationName=test Nodes=render-7 State=ACTIVE",
                     "ReservationName=test Nodes=render-7.local State=ACTIVE",
                     "ReservationName=test Nodes=(null) State=INACTIVE"):
            self.reservations = text
            blocked()
        self.reservations = EMPTY
        for queue in ("", "29|COMPLETING", "garbage", "29|RUNNING\n29|RUNNING"):
            self.queue = queue
            blocked()
        self.queue = "29|RUNNING"
        for wrong in ("4(IDX:3-7)", "4(IDX:4,4,4,4)", "4(IDX:5-8)", "4", "unknown"):
            self.jobs["29"] = OTHER.replace("4(IDX:4-7)",wrong)
            blocked()
        self.jobs["29"] = OTHER
        for node in ("","NodeName=render-7","NodeName=render-7 State=MIXED AllocTRES=gres/gpu=5",
                     "NodeName=render-7 State=MIXED+DRAIN AllocTRES=gres/gpu=4",
                     "NodeName=render-7 State=RESERVED AllocTRES=gres/gpu=4"):
            self.node = node
            blocked()
        with patch.object(subprocess,"check_output",side_effect=subprocess.TimeoutExpired("squeue",6)):
            blocked()

    def test_no_automatic_remap_when_job_pids_and_gres_disagree(self):
        rows = {k:{"pids":[]} for k in self.inventory}
        rows["6"]["pids"] = [301]
        rows["10"]["pids"] = [302]
        rows["8"]["pids"] = [999]
        proof = []
        self.assertEqual(slurm.blocked_minors(SITE,self.inventory,HOST,rows,proof),{"6","10","9","5","13"})
        self.assertTrue(proof[0]["consistent"])
        rows["6"]["pids"] = []
        rows["8"]["pids"].append(301)
        proof.clear()
        self.assertEqual(slurm.blocked_minors(SITE,self.inventory,HOST,rows,proof),set(self.inventory))
        self.assertEqual(proof[0]["observed_minors"],["10","8"])
        self.assertFalse(proof[0]["consistent"])
        with self.assertRaisesRegex(ValueError,"disagrees"):
            slurm.assigned(ENV,SITE,self.inventory,HOST,rows)

    def test_unknown_job_or_ambiguous_process_table_is_not_idle(self):
        rows = {k:{"pids":[301] if k=="6" else []} for k in self.inventory}
        for text in ("", "unavailable", "PID JOBID\n301 88", "PID JOBID\n301 29\n301 29"):
            self.pid_table = text
            self.assertEqual(slurm.blocked_minors(SITE,self.inventory,HOST,rows),set(self.inventory))
