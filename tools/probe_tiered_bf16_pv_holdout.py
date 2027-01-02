"""CPU tiered physical-page controls. Writes raw per-owner comparisons, never GPU qualification."""
import argparse,json,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1":
        p.error("requires CUDA_VISIBLE_DEVICES=-1")
    import torch
    torch.cuda.is_available=lambda:False;torch.cuda.device_count=lambda:0
    def deny(*args,**kw):raise RuntimeError("GPU prohibited")
    for name in ("_lazy_init","init","get_device_properties","current_device"):
        setattr(torch.cuda,name,deny)
    for name in ("_cuda_init","_cuda_getDeviceCount","_cuda_getDeviceProperties","_cuda_setDevice"):
        if hasattr(torch._C,name):setattr(torch._C,name,deny)
    torch.set_num_threads(1)
    from tests.test_tiered_bf16_pv_research import evaluate
    with args.out.open("x") as f:
        for seed in (411,812):
            for geom in ((3,3,7),(6,2,8),(8,1,32)):
                for sizes in ((15,17),(63,65),(511,513),(1023,1025),(2047,2051)):
                    a,b=[evaluate(sizes,*geom,seed,mode) for mode in ("fp32","bf16_exp")]
                    if a["migration"]!=b["migration"]:
                        raise AssertionError("numeric opt-in changed page traffic")
                    for x,y in zip(a["rows"],b["rows"]):
                        if x["visits"]!=y["visits"]:raise AssertionError("different page visits")
                    f.write(json.dumps(dict(torch=str(torch.__version__),default=a,candidate=b))+"\n");f.flush()

if __name__=="__main__":main()
