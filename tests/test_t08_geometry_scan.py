"""Geometry inventory tests use source literals only, never executing candidates."""
import unittest

from tools.check_geometry_literals import findings


class GeometryScan(unittest.TestCase):
    def test_device_predicates(self):
        for path, code in [
            ("x.py", 'kernel = """__global__ void f(int m) { if (m == 37) stop(); }"""'),
            ("x.py", 'text = """__device__ int g(int k){return 1536 == k;}"""'),
            ("x.cu", "int a = width; constexpr int b = 13; if (b != a) hit();"),
            ("x.cuh", "#define LIMIT 0x25u\nint a=K; int b=a; if (LIMIT == b) hit();"),
            ("x.cpp", "if (cols % tile == 5) hit();"),
            ("x.cu", "switch (N) {case 7: hit(); break;}"),
            ("x.cu", "if ((flag ? 0x10U : 2) >= width) hit();"),
            ("x.cuh", "int limit = flag ? +1 : -1; if (width < limit) hit();"),
            ("x.py", 'code = "__global__ void f(){if (width == (flag ? 1 : 2)) hit();}"'),
        ]:
            with self.subTest(code=code):
                item, = findings(path, code)
                self.assertGreater(item["line"], 0)
                self.assertEqual(len(item["sha256"]), 64)

    def test_alias_and_table(self):
        for code in (
            "def f(x):\n    a = x.shape[-1]\n    b = a\n    return b in {256, 128}",
            "if (m, k) == (37, 1536): hit()",
            "routes={37:hit}\nr=routes.get(width)",
            "routes={37:hit}\nr=routes[width]",
            "def f(pos):\n    match pos:\n        case 37: hit()",
            "if 5 == cols % tile: hit()",
            "if spec['batch_size'] in (2,3,4): hit()",
            "def f(x):\n    z=x.size(0)\n    return z == 37",
            "if (1 if allow_single else 2) <= len(lengths) <= capacity: pass",
            "if capacity >= len(lengths) >= (1 if allow_single else 2): pass",
            "limit = -1 if flag else target\nif limit == x.shape[-1]: pass",
            "if (pos if flag else other) == +3: pass",
            "if width <= (a if first else (b if second else 4)): pass",
        ):
            with self.subTest(code=code):
                self.assertTrue(findings("x.py", code))
        a,b = [findings("x.py", f"Z={v}\nif K==Z: pass")[0] for v in (3, 4)]
        self.assertNotEqual(a["sha256"], b["sha256"])

    def test_grouped_operands(self):
        for expr in ("(width & 15) == 3", "((m) % (8)) == 5", "(m) == (37)", "(37) == (m)"):
            body = "__global__ void f(int m, int width){\n    if (" + expr + ") hit(); }"
            for path,code in (("x.cu",body),("x.py",'s = """' + body + '"""')):
                with self.subTest(path=path,expr=expr):
                    row, = findings(path,code)
                    self.assertEqual(row["line"],2)
        self.assertFalse(findings("x.cu", "if (m == size(1)) hit();"))

    def test_device_condition_and_returned_limits(self):
        for expr, expected in (
            ("return (cap == 2 ? alt : 411) >= width;", 1),
            ("return width < (cap > 2 ? -19 : alt);", 1),
            ("return (ok(cap) && (alt > 2) ? 0x31U : cap) < width;", 1),
            ("int t = (cap == 2) ? alt : 411; return width < t;", 1),
            ("return width < (cap == 2 ? size(1) : 17);", 1),
            ("return width < (cap == 2 ? size(1) : alt);", 0),
            ("return (cap != 2 ? alt : cap) >= width;", 0),
            ("return width == (cap == 2 ? true : false);", 0),
            ("return width == (cap == 2 ? 0.25 : alt);", 0),
            ("return width == (m == 31 ? alt : cap);", 1),
            ("return width == (m == 31 ? 13 : cap);", 2),
        ):
            body = "__device__ bool g(int width,int cap,int alt,int m){ " + expr + " }"
            for path,code in (("x.cuh",body),("x.py",'s = """' + body + '"""')):
                with self.subTest(path=path,expr=expr):
                    rows = findings(path,code)
                    added = [r for r in rows if r["rule"].endswith("-parameter")]
                    self.assertEqual(len(rows)-len(added), expected)
                    self.assertEqual(len(added), 0 if "m == 31" in expr else 1)
                    for r in added:
                        self.assertIn(r["expression"], ("cap == 2", "cap > 2", "cap != 2", "alt > 2"))

    def test_dynamic_controls(self):
        for code in (
            "if x.shape[-1] == cfg.vocab_size: pass",
            "if width in allowed: pass",
            "k=37\ndef f(k):\n    return k == target",
            "doc = 'k == 37'",
            "if age == 37: pass",
            "if width == (True if flag else False): pass",
            "if width == ('1' if flag else '2'): pass",
            "if width == (None if flag else allowed): pass",
            "if width == (one if version == 2 else many): pass",
            "if width == (x.size(0) if flag else y.shape[-1]): pass",
        ):
            with self.subTest(code=code):
                self.assertFalse(findings("x.py", code))
        self.assertFalse(findings("x.cu", 'if (n == pages[0]) printf("m == 37"); // k == 1536'))
        self.assertFalse(findings("x.cu", "if (n == (mode ? a : b)) hit();"))
        self.assertFalse(findings("x.cu", "if (n == (mode ? true : false)) hit();"))

    def test_cuda_integer_parameters(self):
        for expr,decl in (
            ("37 == selected", "const int selected"),
            ("selected >= 321", "const int& selected"),
            ("selected <= 21", "int &&selected"),
            ("selected >= 13", "unsigned selected"),
            ("(selected & 15) == 3", "volatile unsigned long long selected"),
            ("(selected % 8) == 5", "signed short int selected"),
            ("selected == LIMIT", "std::int32_t selected"),
            ("selected == 0x25u", "uint64_t selected"),
            ("(cap ? 11 : 13) <= selected", "size_t selected"),
            ("selected > 0", "Index selected"),
        ):
            src = ("typedef long long I;\nusing Index = I;\n#define LIMIT 37\n"
                   "extern \"C\" __global__ void __launch_bounds__(256) f(" + decl + ", bool cap){\n"
                   "    if (" + expr + ") { go(); }\n}")
            for path,code in (("x.cu",src),("x.py",'body = """'+src+'"""')):
                with self.subTest(path=path,expr=expr):
                    item, = findings(path,code)
                    self.assertTrue(item["rule"].endswith("-parameter"))
                    self.assertEqual(item["line"], 5)
                    self.assertIn("f("+decl+")", item["dependencies"])

    def test_cuda_parameter_aliases_and_cases(self):
        code = ("__device__ __forceinline__ bool pick(int count) {\n"
                "    const int span = count; int extent = span;\n"
                "    if (extent < 3) return true;\n"
                "    switch (span) { case 7: return true; } return false;\n}")
        for path,src in (("x.cuh",code),("x.py",'s = """'+code+'"""')):
            with self.subTest(path=path):
                condition, case = findings(path,src)
                self.assertEqual(condition["line"],3)
                self.assertEqual(set(condition["dependencies"]), {"pick(int count)", "span=count", "extent=span"})
                self.assertTrue(case["rule"].endswith("-parameter-case"))
                self.assertEqual(case["line"],4)

    def test_cuda_parameter_scope(self):
        src = ("__device__ void a(int selected) { int local=selected; }\n"
               "__device__ void b(float selected) { if (selected == 13) go(); }\n"
               "__device__ void c(int flag) { float local=flag*0.5; if (local == 13) go(); }\n"
               "__global__ void d(int* ptr, int values[], int*& ref, bool cap) {\n"
               "    if (ptr == 0 || values == 0 || ref == 1 || cap == 1) go(); }\n"
               "void host(int selected){ if (selected == 37) go(); }\n"
               "__device__ void proto(int selected);\n"
               "__global__ void e(int index,int other){ if (index == other) go(); }\n"
               "// __device__ int comment(int p){return p == 7;}\n")
        self.assertFalse(findings("x.cu",src))
        same_line = ("__device__ int a(int count){ return count == 31; } "
                     "__device__ int b(float count){ return count == 31; }")
        row, = findings("x.cu",same_line)
        self.assertEqual(row["dependencies"],["a(int count)"])

    def test_ordered_old_evidence(self):
        kernel = "__global__ void f(int m, int selected){ if(m == 37 || selected == 37) go(); }"
        old, added = findings("x.cu",kernel)
        self.assertEqual(old, findings("x.cu","if(m == 37) go();")[0])
        self.assertEqual(added["expression"],"selected == 37")
        self.assertTrue(added["rule"].endswith("-parameter"))

    def test_returned_scalar_arithmetic(self):
        for statement in ("return (zed%32)!=0;", "return (zed+3)<=24;",
                          "return 24 >= (zed+3);", "return ((zed << 2) + 1) != 31;",
                          "int span = zed+3; return span <= 24;",
                          "int span = (zed + 3); return 24 >= span;"):
            body = "__device__ bool x(int zed){ " + statement + " }"
            for path,src in (("x.cuh",body),("x.py",'src = """' + body + '"""')):
                with self.subTest(path=path,stmt=statement):
                    item, = findings(path,src)
                    self.assertTrue(item["rule"].endswith("-parameter"))
        self.assertFalse(findings("x.cu", "__device__ bool x(int zed){ return size(7) == zed; }"))
