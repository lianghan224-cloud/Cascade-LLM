"""Recheck both approved archives before reporting any complete formal denominator."""
import argparse
from pathlib import Path

from .practical_device import require
from .practical_launch import load
from .t07_scenes import MODELS, ORDER, ROLES
from .t07_selection import digest as pin
from .t08_campaign import atomic, lock, study


def verify(args):
    catalog=load(args.catalog)
    require(pin(catalog)==args.approval and set(catalog)==set(MODELS),"changed or partial submission")
    common=None
    ledger={}
    total=0
    for model in MODELS:
        paths=catalog[model]
        out=Path(paths["out"]).resolve()
        profile=load(out/"profile.json")
        require(profile["archive"]=="T07" and profile["model"]==model and profile["device"]=="cuda"
                and profile["scope"]=="formal" and not profile["joint"],"diagnostic or wrong panel")
        data=argparse.Namespace(kit=args.kit,root=args.root,selection=args.selection,
            registry=args.registry,approval=args.registry_approval,
            checkpoint=Path(paths["checkpoint"]).resolve(),out=out,profile=out/"profile.json",
            permit=Path(paths["permit"]),pin=paths["pin"],action="review",stop_after=None,interrupt_after_actor=None)
        with lock(out):
            study(data)
            ident=load(out/"identity.json")
            status=load(out/"summary.json")
            require(ident["input_order"]==list(ORDER) and status["cases"]==len(ORDER) and
                    status["roles"]==len(ROLES)*len(ORDER),"incomplete formal model")
            total+=status["requests"]
            config={k:ident[k] for k in ("selection","precision","environment","wheel","version","placement")}
            require(common is None or common==config,"unpaired versions or selections")
            common=config
            for i,key in enumerate(ORDER):
                cert=load(out/f"{i:06}.certificate.json")
                report=load(out/cert["attempt"]/"report.json")
                from .t08_policy import require_panel
                require_panel(report,profile["cases"][i])
                require(set(report["pairs"])==set(ROLES) and report["r7"]["scope"]=="full","missing formal role")
                ledger[model+"/"+key]=dict(strict=report["strict"],result=cert["result"],seal=pin(cert))
    require((len(ledger),total,len(ledger)*len(ROLES))==(30,112,180),"changed T07 denominator")
    return dict(scope="T08_FORMAL_NUMERICAL",numerical_policy=ident["numerical_policy"],identity=common,cases=ledger,roles=len(ledger)*len(ROLES),
                requests=total,practical=True,strict=all(x["strict"] for x in ledger.values()),
                production_qualification=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(allow_abbrev=False)
    for name in ("kit","root","selection","catalog","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--approval",required=True)
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--registry-approval",required=True)
    args=p.parse_args()
    atomic(args.out,verify(args))
