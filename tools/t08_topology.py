"""One host, independently ordered rental, process and model partitions.

These functions operate on supplied metadata only. A topology is not an
authorization and never enumerates devices.
"""
from .practical_device import pci_address, require, uuid_ok


def allocation(devices, ranks):
    """Return canonical physical pins and an explicitly ordered compute subset."""
    require(type(devices) is list and devices and type(ranks) is list and ranks,
            "missing physical inventory or ordered compute subset")
    pins = []
    for pin in devices:
        require(type(pin) is dict and set(pin) == {"uuid", "pci"} and uuid_ok(pin["uuid"])
                and type(pin["pci"]) is str, "expected full GPU UUID and PCI address")
        pci = pci_address(pin["pci"])
        require(int(pci.split(":")[-1].split(".")[0],16) < 32, "invalid PCI device number")
        pins.append(dict(uuid=pin["uuid"],pci=pci))
    ids = [pin["uuid"] for pin in pins]
    require(len({u.casefold() for u in ids}) == len({p["pci"] for p in pins}) == len(pins),
            "duplicate physical UUID or PCI address")
    require(all(uuid_ok(u) and u in ids for u in ranks) and len(set(ranks)) == len(ranks),
            "unrented, repeated or ambiguous compute UUID")
    return pins,list(ranks)


def normalize(topology, layers):
    """Check consecutive, nonempty logical stages and physical process ownership."""
    require(type(topology) is dict and set(topology)=={"devices","ranks","layer_counts","local"}
            and type(layers) is int and layers>0, "expected a complete pipeline topology")
    pins,ranks = allocation(topology["devices"],topology["ranks"])
    counts,local = topology["layer_counts"],topology["local"]
    require(type(local) is bool and type(counts) is list and counts
            and all(type(n) is int and n>0 for n in counts) and sum(counts)==layers,
            "layer partition must cover the model exactly")
    require(len(ranks) == (1 if local else len(counts)),
            "each worker owns exactly one device and every logical stage needs an owner")
    return dict(devices=pins,ranks=ranks,layer_counts=list(counts),local=local)


def ownership(topology):
    """For each compute process return the indices of its logical stages."""
    return ([list(range(len(topology["layer_counts"])))] if topology["local"]
            else [[i] for i in range(len(topology["ranks"]))])


def physical_bytes(topology, logical_bytes):
    """Co-located logical stages share one device and must fit simultaneously."""
    require(len(logical_bytes)==len(topology["layer_counts"])
            and all(type(x) is int and x>0 for x in logical_bytes), "missing per-stage budget")
    return [sum(logical_bytes[i] for i in group) for group in ownership(topology)]
