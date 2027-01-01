"""Supplement the release inventory with geometry-sensitive predicates.

No import or execution of scanned code. Findings are review locations, not
automatic exclusions or qualifications. The existing strict inventory remains
a separate gate. Use --walk only with an explicitly selected scripts directory.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess


_NATIVE = {".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp"}
_DIM = re.compile(
    r"(?:^|_)(?:m|n|k|batch|batch_size|batch_width|requests|request_count|owners|width|rows|cols|"
    r"tail|remainder|tile|chunk|vocab|vocab_size|hidden_size|intermediate_size|head_dim|num_heads|"
    r"seq_len|lengths?|context_length|position|pos|token_id|layer_id|shape|top_k)$", re.I)
_ID = r"[A-Za-z_]\w*"
_INT = r"(?:0[xX][a-fA-F0-9]+|0[bB][01]+|\d+)[uUlL]*\b"
_VALUE = rf"(?:{_INT}|{_ID})"
_OPERAND = rf"{_VALUE}(?:\s*[%&]\s*{_VALUE})?"
_GROUP = re.compile(rf"\(\s*{_OPERAND}\s*\)")
# A conditional can itself contain comparisons and calls. Keep the guard
# separate from its two values, including in a local threshold definition.
_ARGS = r"\([^(){};?:]*\)"
_GUARD = rf"(?:[^(){{}};?:,]|\((?:[^(){{}};?:]|{_ARGS})*\))+"
_BRANCH = rf"(?:(?:[+-]\s*)?{_INT}|{_ID}(?:\s*{_ARGS})?)"
_CHOICE = rf"{_GUARD}\?\s*{_BRANCH}\s*:\s*{_BRANCH}"
_SIDE = rf"(?:\(\s*{_CHOICE}\s*\)|{_OPERAND})"
_PREDICATE = re.compile(
    rf"(?<![\w.])(?P<a>{_SIDE})\s*(?P<op>==|!=|<=|>=|<|>)\s*(?P<b>{_SIDE})(?![\w.])")
_SKIPPED = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""",re.S)


# A second, function-local pass also reviews scalar integer arguments in
# CUDA declarations. They need not use a conventional geometry name.
_DEVICE = re.compile(
    rf"\b__(?:global|device)__\b[^;{{}}]*?\b({_ID})\s*"
    rf"\(((?:[^;{{}}()]|\([^;{{}}()]*\))*)\)\s*(?:(?:const|volatile|noexcept)\s*)*\{{")
_INTEGER = re.compile(
    r"(?:(?:signed|unsigned)(?: (?:char|short|int|long|long long)(?: int)?)?|"
    r"(?:char|short|int|long|long long)(?: int)?|"
    r"(?:std::)?(?:size_t|ptrdiff_t|u?int(?:8|16|32|64|ptr|max)_t))")
_TYPEDEF = re.compile(rf"\b(?:typedef\s+([\w:\s]+?)\s+({_ID})|using\s+({_ID})\s*=\s*([\w:\s]+?))\s*;")
_BINDING = re.compile(rf"(?:#\s*define\s+({_ID})\s+|\b({_ID})\s*=\s*)(?![=])"
                      rf"({_SIDE}|{_CHOICE})\s*(?=[;,\n]|$)")



# Arithmetic offsets in formal bounds, not arbitrary C++ calls. The values
# on the two sides of a predicate remain independently classified.
_FORMAL_OPERAND = rf"{_VALUE}(?:\s*(?:<<|>>|[%&|^+*/-])\s*{_VALUE})*"
_FORMAL_GROUP = re.compile(rf"\(\s*{_FORMAL_OPERAND}\s*\)")
_FORMAL_SIDE = rf"(?:\(\s*{_CHOICE}\s*\)|{_FORMAL_OPERAND})"
_FORMAL_PREDICATE = re.compile(
    rf"(?<![\w.])(?P<a>{_FORMAL_SIDE})\s*(?P<op>==|!=|<=|>=|<|>)\s*(?P<b>{_FORMAL_SIDE})(?![\w.])")
_FORMAL_BINDING = re.compile(rf"(?:#\s*define\s+({_ID})\s+|\b({_ID})\s*=\s*)(?![=])"
                             rf"({_FORMAL_SIDE}|{_CHOICE})\s*(?=[;,\n]|$)")


def _formal_operands(body):
    # Parentheses directly after return are grouping, not a call like size(1).
    def group(match):
        prefix = match.string[:match.start()].rstrip()
        if (prefix and (prefix[-1].isalnum() or prefix[-1] == "_")
                and not re.search(r"\breturn$", prefix)):
            return match.group()
        return " " + match.group()[1:-1] + " "
    while True:
        flat = _FORMAL_GROUP.sub(group, body)
        if body == flat:
            return flat
        body = flat


def _bindings(text, pattern=_BINDING):
    definitions = {}
    for match in pattern.finditer(text):
        name = match[1] or match[2]
        definitions.setdefault(name,[]).append(match[3])
    return definitions


def _integer_type(text, aliases):
    # References still compare the integer value. Pointers, including
    # references to pointers, retain their '*' and fail the scalar grammar.
    text = text.rstrip().rstrip("&")
    kind = " ".join(word for word in text.split() if word not in ("const", "volatile"))
    return kind in aliases or bool(_INTEGER.fullmatch(kind))


def _device_scopes(clean):
    if "__global__" not in clean and "__device__" not in clean:
        return
    # Match balanced bodies after masking comments and quoted text. Only
    # translation-unit aliases may be inherited by another function.
    stack, ends, outside = [], {}, []
    start = 0
    for brace in re.finditer(r"[{}]", clean):
        pos = brace.start()
        if brace[0] == "{":
            if not stack:
                outside.append(clean[start:pos])
            stack.append(pos)
        elif stack:
            ends[stack.pop()] = pos
            start = pos + 1
    if not stack:
        outside.append(clean[start:])
    surface = "\n".join(outside)
    aliases = set()
    for alias in _TYPEDEF.finditer(surface):
        if _integer_type(alias[1] or alias[4], aliases):
            aliases.add(alias[2] or alias[3])
    globals_ = _bindings(surface)
    for signature in _DEVICE.finditer(clean):
        start = signature.end()
        stop = ends.get(start-1)
        if stop is None:
            continue
        params, shadow = {}, set()
        for field in signature[2].split(","):
            decl = field.partition("=")[0].strip()
            name = re.search(rf"({_ID})$", decl)
            if not name:
                continue
            shadow.add(name[1])
            if _integer_type(decl[:name.start()], aliases):
                params[name[1]] = signature[1] + "(" + " ".join(decl.split()) + ")"
        if params:
            outer = {k:v for k,v in globals_.items() if k not in shadow}
            yield start, stop, params, outer


def _finding(line, rule, expression, sources):
    evidence = sorted(set(sources))
    text = " ".join(expression.split())
    key = json.dumps([rule,text,evidence],ensure_ascii=False).encode()
    return dict(line=line,rule=rule,expression=text,dependencies=evidence,
                sha256=hashlib.sha256(key).hexdigest())


def _native(text, first_line, mode):
    clean = _SKIPPED.sub(lambda m: re.sub(r"[^\n]"," ",m.group()), text)
    # Flatten only grouped operands, retaining offsets and line numbers.
    # Keep calls and switch selectors intact, e.g. size(1) and switch(k).
    while True:
        def operand(match):
            pos = match.start() - 1
            while pos >= 0 and match.string[pos].isspace():
                pos -= 1
            if pos >= 0 and (match.string[pos].isalnum() or match.string[pos] == "_"):
                return match.group()
            return " " + match.group()[1:-1] + " "
        grouped = _GROUP.sub(operand, clean)
        if grouped == clean:
            break
        clean = grouped
    # Preserve every original occurrence, expression, dependency and digest.
    # A predicate on an integer parameter adds an independent review location
    # only when the conventional dimension rule did not already cover it.
    covered = set()
    for offset, finding in _native_rules(clean, first_line, mode, {}, {}):
        covered.add(offset)
        yield finding
    for start, stop, params, inherited in _device_scopes(clean):
        line = first_line + clean.count("\n", 0, start)
        for offset, finding in _native_rules(_formal_operands(clean[start:stop]), line,
                                              mode+"-parameter", params, inherited):
            if start + offset not in covered and any(p in params.values() for p in finding["dependencies"]):
                yield finding


def _native_rules(clean, first_line, mode, params, inherited):
    definitions = {**inherited, **_bindings(clean, _FORMAL_BINDING if params else _BINDING)}
    comparisons = _FORMAL_PREDICATE if params else _PREDICATE

    def facts(value):
        seen, work = set(), [value]
        dimensions, numbers, links = False, False, []
        while work:
            item = work.pop()
            if item in seen:
                continue
            seen.add(item)
            if "?" in item:
                # Only the two returned values can be the compared operands.
                arms = item.strip("() ").split("?", 1)[1].split(":")
                work.extend(arm.strip() for arm in arms)
                continue
            numbers |= bool(re.fullmatch(rf"[+-]?\s*{_INT}",item))
            for name in re.findall(rf"\b{_ID}\b",item):
                dimensions |= bool(_DIM.search(name))
                if name in params:
                    dimensions = True
                    links.append(params[name])
                for dep in definitions.get(name, ()):
                    links.append(f"{name}={dep}")
                    work.append(dep)
        return dimensions,numbers,links

    def predicates(start, stop):
        for match in comparisons.finditer(clean, start, stop):
            a,b = facts(match["a"]),facts(match["b"])
            if a[0] and b[1] or b[0] and a[1]:
                yield match.start("op"), _finding(first_line+clean.count("\n",0,match.start()),mode,match[0],a[2]+b[2])
            # The outer match consumed the guard. Check its own predicate
            # without treating a literal in that guard as a returned value.
            for side in ("a", "b"):
                if "?" in match[side]:
                    begin = match.start(side)
                    yield from predicates(begin+1, begin+match[side].index("?"))
    yield from predicates(0,len(clean))
    for block in re.finditer(rf"\bswitch\s*\(\s*({_ID})\s*\)\s*\{{([^}}]*)",clean):
        dim,_,links = facts(block[1])
        if dim:
            for case in re.finditer(rf"\bcase\s+({_VALUE})\s*:",block[2]):
                _,number,extra = facts(case[1])
                if number:
                    pos = block.start(2)+case.start()
                    yield pos, _finding(first_line+clean.count("\n",0,pos),mode+"-case",
                                   f"switch({block[1]}) {case[0]}",links+extra)


class _Python(ast.NodeVisitor):
    def __init__(self):
        self.scopes = []
        self.out = []

    def _scope(self, node):
        # A lexical fixed point for direct names, including tuple unpacking.
        # Do not pull definitions from other functions or through parameters.
        local = {}
        if hasattr(node,"args"):
            params = node.args
            for p in [*params.posonlyargs,*params.args,*params.kwonlyargs,params.kwarg,params.vararg]:
                if p is not None:
                    local[p.arg] = []

        def bind(target,value):
            if isinstance(target,ast.Name):
                local.setdefault(target.id,[]).append(value)
            elif isinstance(target,(ast.Tuple,ast.List)):
                values = value.elts if isinstance(value,(ast.Tuple,ast.List)) else [value]*len(target.elts)
                for lhs,rhs in zip(target.elts,values):
                    bind(lhs,rhs)

        stack = list(node.body)
        while stack:
            item = stack.pop()
            if isinstance(item,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda)):
                continue
            if isinstance(item,ast.Assign):
                for target in item.targets:
                    bind(target,item.value)
            elif isinstance(item,(ast.AnnAssign,ast.NamedExpr)) and item.value is not None:
                bind(item.target,item.value)
            stack.extend(ast.iter_child_nodes(item))
        self.scopes.append(local)
        self.generic_visit(node)
        self.scopes.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Module = _scope

    def _facts(self,root):
        work = [(root, len(self.scopes))]
        seen,links = set(),[]
        dim,numeric = False,False
        while work:
            node,depth = work.pop()
            if (node,depth) in seen:
                continue
            seen.add((node,depth))
            if isinstance(node,(ast.Name,ast.Attribute)):
                name = node.id if isinstance(node,ast.Name) else node.attr
                dim |= bool(_DIM.search(name))
                if isinstance(node,ast.Name):
                    for i in reversed(range(depth)):
                        if name in self.scopes[i]:
                            for value in self.scopes[i][name]:
                                if isinstance(value,(ast.Name,ast.Attribute,ast.Constant,ast.Set,ast.List,
                                                     ast.Tuple,ast.Dict,ast.Subscript,ast.BinOp,ast.UnaryOp,
                                                     ast.Call,ast.IfExp)):
                                    links.append(name+"="+ast.unparse(value))
                                    work.append((value,i+1))
                            break
            elif isinstance(node,ast.Constant):
                numeric |= type(node.value) is int
            elif isinstance(node,ast.IfExp):
                # The condition itself is visited separately. A number there
                # does not make either symbolic return value a fixed limit.
                work.extend(((node.body,depth),(node.orelse,depth)))
            elif isinstance(node,ast.Dict):
                work.extend((k,depth) for k in node.keys if k is not None)
            elif isinstance(node,ast.Subscript):
                # Axis selection itself is not a literal routing threshold.
                work.append((node.value,depth))
                if isinstance(node.slice,ast.Constant) and type(node.slice.value) is str:
                    dim |= bool(_DIM.search(node.slice.value))
            elif isinstance(node,ast.Call):
                if isinstance(node.func,ast.Attribute) and node.func.attr in ("size","numel"):
                    dim = True
                elif isinstance(node.func,ast.Name) and node.func.id in ("len","min","max","int","tuple"):
                    work.extend((arg,depth) for arg in node.args)
            elif isinstance(node,(ast.BinOp,ast.UnaryOp,ast.Tuple,ast.List,ast.Set,
                                  ast.MatchValue,ast.MatchOr,ast.MatchSequence)):
                work.extend((child,depth) for child in ast.iter_child_nodes(node))
        return dim,numeric,links

    def _pair(self,node,selector,values,rule):
        a,b = self._facts(selector),self._facts(values)
        if a[0] and b[1] or rule=="predicate" and b[0] and a[1]:
            self.out.append(_finding(node.lineno,rule,ast.unparse(node),a[2]+b[2]))

    def visit_Compare(self,node):
        for lhs,rhs in zip([node.left,*node.comparators],node.comparators):
            self._pair(node,lhs,rhs,"predicate")
        self.generic_visit(node)

    def visit_Match(self,node):
        for case in node.cases:
            self._pair(node,node.subject,case.pattern,"match")
        self.generic_visit(node)

    def visit_Subscript(self,node):
        if isinstance(node.ctx,ast.Load):
            self._pair(node,node.slice,node.value,"table")
        self.generic_visit(node)

    def visit_Call(self,node):
        if isinstance(node.func,ast.Attribute) and node.func.attr=="get" and node.args:
            self._pair(node,node.args[0],node.func.value,"table")
        self.generic_visit(node)

    def visit_Constant(self,node):
        if type(node.value) is str and any(mark in node.value for mark in
                                          ("__global__", "__device__", "__CUDA_ARCH__")):
            self.out.extend(_native(node.value,node.lineno,"embedded-cuda"))


def findings(path,src):
    suffix = Path(path).suffix.lower()
    if suffix in _NATIVE:
        return list(_native(src,1,"native"))
    if suffix != ".py":
        return []
    visitor = _Python()
    visitor.visit(ast.parse(src,filename=path))
    return visitor.out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--index",type=Path,help="JSON path list or map for an extracted snapshot")
    mode.add_argument("--walk",action="store_true",help="read all source files in this scripts directory")
    args=parser.parse_args()
    root=args.root.resolve(strict=True)
    if args.index:
        paths=json.loads(args.index.read_bytes())
    elif args.walk:
        paths=[f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()]
    else:
        raw=subprocess.check_output(["git","ls-files","-z","--cached","--others","--exclude-standard"],cwd=root)
        paths=[f.decode("utf8") for f in raw.split(b"\0") if f]
    report,source=[],{}
    for name in sorted(set(paths)):
        if Path(name).suffix.lower() not in _NATIVE | {".py"}:
            continue
        path=(root/name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("source outside the selected root")
        data=path.read_bytes()
        source[name]=hashlib.sha256(data).hexdigest()
        report.extend(dict(path=name,**row) for row in findings(name,data.decode("utf-8-sig")))
    print(json.dumps(dict(schema="cascade.geometry.review.v1",files=source,findings=report),sort_keys=True))


if __name__=="__main__":
    main()
