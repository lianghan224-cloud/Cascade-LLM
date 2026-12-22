"""Inventory direct legacy runtime constructions/import aliases; static, not execution proof."""
import ast
from pathlib import Path
import json

LEGACY={"DoubleBufferRuntime","Int8DoubleBufferRuntime"}
MIXED={"MixedDtypeRuntime","open_dense_streaming_resources"}

def inventory(root):
    rows=[]
    for directory in ("layer_streaming","tools"):
        for path in sorted((root/directory).rglob("*.py")):
            tree=ast.parse(path.read_bytes())
            imports={n.asname or n.name:n.name for e in ast.walk(tree) if isinstance(e,ast.ImportFrom) for n in e.names}
            for e in ast.walk(tree):
                if not isinstance(e,ast.Call):continue
                name=e.func.id if isinstance(e.func,ast.Name) else e.func.attr if isinstance(e.func,ast.Attribute) else None
                name=imports.get(name,name)
                if name in LEGACY|MIXED:
                    rows.append({"path":path.relative_to(root).as_posix(),"line":e.lineno,
                                 "call":name,"legacy":name in LEGACY})
    return rows

if __name__=="__main__":
    rows=inventory(Path(__file__).resolve().parents[1])
    print(json.dumps(rows,indent=2))
    raise SystemExit(int(any(x["legacy"] and x["path"].startswith("layer_streaming/") for x in rows)))
