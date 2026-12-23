"""SM-named paged provider reports: enumeration is not execution or qualification."""
from layer_streaming.attention.paged.dispatcher import legacy_named_paged_backends
from layer_streaming.device_domains import sm_components

def targets(observed, *expected):
    # Historical alias rows remain visible even when an optional module is unavailable.
    rows={a.name for a,_ in legacy_named_paged_backends()}
    for name in (*observed,*expected):
        try:sm_components(name)
        except ValueError:continue  # e.g. a cross-SM algorithm or a device display name
        rows.add(name)
    return tuple(sorted(rows,key=sm_components))

def observed_execution(hardware,arch,provider):
    row=hardware.get("providers",{}).get(provider,{})
    return bool(hardware.get("hardware",{}).get("architecture")==arch and
        row.get("provider")==provider and row.get("physical_hardware_available") is True and
        row.get("bundle_load_path_present") is True and row.get("executed") is True)

def matrix_status(hardware,arch,contract,final):
    item=hardware.get("providers",{}).get(arch,{})
    examined=arch==contract.architecture and observed_execution(hardware,arch,contract.provider_name)
    # Preserve the report of a different row as provenance, never lift it into this contract.
    status=final if examined else ("unsupported" if item.get("status")=="unsupported" else "declared")
    return examined,status
