"""Static projection preparation. No tensor, descriptor or CUDA allocation.

The Lt ABI sizes below are sizeof the public opaque structs in cuBLASLt
12.1.3.1 (64-bit uint64 arrays). The extra host reserve is a conservative
planning estimate for Python mappings, wrappers and ExitStack callbacks,
not a measurement of private library or driver memory.
"""
from dataclasses import dataclass


_LAYOUT_BYTES = 8 * 8
_PREFERENCE_BYTES = 8 * 8
_OP_BYTES = 23 * 8
_RESULT_BYTES = 96  # Heuristic result (includes its 64-byte algorithm).
_VECTOR_PARAMS_BYTES = 72  # CUDA_KERNEL_NODE_PARAMS_v2, CUDA 12.1 Linux x86_64.
# A three-layout checked plan retained about 3.6 KiB under CPython 3.10.
# Round up to two 4 KiB pages per checked plan, four per handle domain.
_PLAN_RESERVE = 8 << 10
_DOMAIN_RESERVE = 16 << 10
# cuBLASLt preference cap for all four real BF16 pointers on this ABI.
VECTOR_BYTES = 16
# cuBLASLt 12.1.3.1: SPLITK_SUPPORT and REDUCTION_SCHEME_MASK are
# 32-bit capabilities. INNER_SHAPE_ID and CLUSTER_SHAPE_ID are uint16.
DOWN_CAP_BYTES = 2*4 + 2*2


def valid_projection_grid(grid):
    """CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_{X,Y,Z} on the pinned SM89 target."""
    return (type(grid) is list and len(grid) == 3
            and all(type(v) is int and v > 0 for v in grid)
            and grid[0] < 2**31 and max(grid[1:]) < 2**16)


def vector_pitch(vocab, hidden):
    """All three actual leading dimensions must admit the full alignment."""
    return (2*vocab) % VECTOR_BYTES == (2*hidden) % VECTOR_BYTES == 0


@dataclass(frozen=True)
class Preparation:
    max_decode: int
    streams: int
    domains: int
    operations: int
    head_widths: tuple
    heuristic_count: int
    workspace_bytes: int
    logical_head: bool = False
    fragment_head: bool = False
    vector_head: bool = False
    logical_qkv: bool = False
    vector_lookups: int = 0
    head_extra_layouts: int = 0
    head_lookups: int = 0
    mixed_owners: int = 0
    mixed_checks: int = 0
    input_owners: int = 0
    stage_lookups: int = 0
    selection_bytes: int = 0
    down_queries: int = 0
    down_cap_bytes: int = 0

    @property
    def head_queries(self):
        # Counts queries, not launches. Nominal owner lengths and endpoint
        # geometries are inspected without computing any additional logits.
        if self.vector_head or self.stage_lookups:
            return max(self.vector_lookups, self.stage_lookups)
        if self.fragment_head:
            return 3*self.streams + 1
        return self.head_lookups

    @property
    def multi(self):
        return self.max_decode > 1

    @property
    def decode_widths(self):
        return range(1, self.max_decode + 1)

    @property
    def check_count(self):
        return self.operations * max(0, self.max_decode - 1)

    @property
    def layout_count(self):
        # Every admitted operation at each multi-row M owns X, W and Y.
        return 3 * self.check_count

    @property
    def opaque_bytes(self):
        # One temporary single-row heuristic at a time during setup.
        setup = (3 * _LAYOUT_BYTES + _PREFERENCE_BYTES + _RESULT_BYTES if self.domains else 0)
        graph = 0
        if self.streams:
            # A common weight, two layouts per logical branch, all
            # preferences/results retained until launch and one check.
            graph = ((1 + 2*self.streams)*_LAYOUT_BYTES +
                     self.streams*(_PREFERENCE_BYTES + _RESULT_BYTES) + _RESULT_BYTES)
            # Down can keep every live layout in scope while checking one
            # extra nominal pair at a time. Its two temporary results and
            # the numerical flags coexist with the real submission plan.
            # The original query, lane-end capture and kernel grid
            # inspection are disjoint. At most (queries-1)//2 lanes
            # can be cuts. Keep one ID/graph pair and one tail per cut.
            temporary = 2*(_LAYOUT_BYTES + _RESULT_BYTES)
            if self.down_cap_bytes:
                tails = 8*((self.down_queries-1)//2)
                temporary = max(temporary, 16 + tails + max(36,_VECTOR_PARAMS_BYTES))
            down = (graph + temporary + 8*self.down_queries + self.down_cap_bytes
                    if self.down_queries else 0)
            if self.logical_qkv and not self.head_extra_layouts:
                # The two nominal layouts exist only inside one branch lookup.
                # A full Head's three temporary layouts already cover this peak.
                graph += 2*_LAYOUT_BYTES
            if self.logical_head:
                # Bound even overlapping lifetimes of the selected-row layouts,
                # preference, heuristic/check results and all uint64 Cap values.
                graph += 8*self.head_queries
                if self.head_extra_layouts:
                    graph += self.head_extra_layouts*_LAYOUT_BYTES + _PREFERENCE_BYTES + 2*_RESULT_BYTES
            if self.vector_head or self.stage_lookups:
                # This pre-dispatch probe is mutually exclusive with the
                # logical Head and cannot overlap another projection.
                vector = 3*_LAYOUT_BYTES + _PREFERENCE_BYTES + 2*_RESULT_BYTES + 8 + _VECTOR_PARAMS_BYTES
                # Two inquiries, when reachable, use non-overlapping stacks.
                # The second checks four scalar alignment capabilities.
                if self.vector_lookups > 1:
                    vector += 4*8
                graph = max(graph, vector)
            graph = max(graph, down)
        return ((self.domains + bool(self.streams))*_OP_BYTES + self.layout_count*_LAYOUT_BYTES
                + self.heuristic_count*_RESULT_BYTES + max(setup, graph))

    @property
    def host_reserve_bytes(self):
        # Graph preparation also owns a private stream/event and branch
        # metadata per owner. It is reused across layers, never per token.
        return (self.opaque_bytes + (self.domains + bool(self.streams))*_DOMAIN_RESERVE
                + (self.check_count + 2*self.streams + self.head_queries
                   + self.down_queries + int(self.logical_qkv)
                    + (self.mixed_checks or int(bool(self.mixed_owners))))*_PLAN_RESERVE)

    def as_dict(self):
        return dict(max_decode=self.max_decode, streams=self.streams, domains=self.domains,
                    operations=self.operations, head_widths=list(self.head_widths),
                    heuristic_count=self.heuristic_count, check_count=self.check_count,
                    layout_count=self.layout_count, opaque_bytes=self.opaque_bytes,
                    host_reserve_bytes=self.host_reserve_bytes, workspace_bytes=self.workspace_bytes,
                    **(dict(logical_qkv=True) if self.logical_qkv else {}),
                    **(dict(down_queries=self.down_queries) if self.down_queries else {}),
                    **(dict(down_cap_bytes=self.down_cap_bytes) if self.down_cap_bytes else {}),
                    **(dict(mixed_owners=self.mixed_owners) if self.mixed_owners else {}),
                    **(dict(mixed_checks=self.mixed_checks) if self.mixed_checks else {}),
                    **(dict(input_owners=self.input_owners) if self.input_owners else {}),
                    **(dict(logical_head=True) if self.logical_head else {}),
                    **(dict(fragment_head=True) if self.fragment_head else {}),
                    **(dict(vector_head=True) if self.vector_head else {}),
                    **(dict(selection_bytes=self.selection_bytes) if self.selection_bytes else {}),
                    **(dict(stage_lookups=self.stage_lookups) if self.stage_lookups else {}),
                    **(dict(vector_params_bytes=_VECTOR_PARAMS_BYTES)
                       if self.vector_head or self.stage_lookups else {}),
                    **(dict(head_queries=self.head_queries, head_extra_layouts=self.head_extra_layouts if self.logical_head else 3)
                       if self.head_queries else {}))


def stage_pitch(vocab, hidden):
    """One BF16 m16n8k16 instruction, without a partial inner group or word tile."""
    return not (hidden % 16 or vocab % 8)


def _stage_bound(local, owners, context, chunk, work):
    from .input_bmm import head_layout, projection_geometry
    g = local.geometry
    if (not owners or context < 2 or not stage_pitch(g.vocab_size, g.hidden_size)
            or head_layout(local, phase="prefill")[0] != g.vocab_size):
        return 0
    if any(type(n) is not int or n <= 0 for n in (chunk, work)):
        raise ValueError("cooperative projection needs the live Prefill bounds")
    projection_geometry(g.hidden_size, {"lm_head": (g.vocab_size,)})
    owners = min(owners, work)
    rows = min(work, owners * min(chunk, context - 1))
    if rows >= 2**31:
        raise ValueError("out-of-range cooperative projection geometry")
    # Full-row and interior domains need at most {total, lengths, prompts}.
    # With no interior, endpoint shapes are either already present or vetoed
    # for lack of common storage. A single owner can only cover q == p == M.
    if owners == 1:
        return 1
    return min(rows, 2 if context == 2 else 2 * owners + 1)


def _selection_bound(width, context, chunk, work, size, pages):
    """Overlapping lifetime of the existing int64 result index on one ticket.

    A proper subset requires a prompt of at least two tokens plus an output
    slot. Every other owner needs at least one input and one output. With
    one-token chunks, some *owner* as well as some row is nonterminal.
    """
    large, small = (3+size-1)//size, (2+size-1)//size
    if context < 3 or pages < large or work <= 1:
        return 0
    owners = min(width, 1+(pages-large)//small)
    count = min(work, owners)-1 if chunk == 1 else min(work-1, owners)
    return count * 8


def _origin_quantum(n, k):
    """Minimum number of BF16 rows between fully aligned X and Y origins."""
    from math import gcd
    return VECTOR_BYTES // gcd(VECTOR_BYTES, 2*n, 2*k)


def down_origins(n, k, lengths):
    """Only the starting addresses of submitted matrices are promised.

    A leading dimension is not a pointer. Lt independently checks both
    real leading dimensions. There is no matrix after the final owner.
    """
    group = _origin_quantum(n, k)
    return all(count % group == 0 for count in lengths[:-1])


def _cut_down_bound(width, context, chunk, work, size, pages, geometry, *, origins=False):
    """Largest number of live plus original queries in a mixed ticket.

    With u predecessors and a last owner, each predecessor consumes at
    least g rows to keep the next X and Y origins aligned. Each cut must
    reserve another prompt position. One response slot is always reserved.
    """
    k,n = geometry.intermediate_size, geometry.hidden_size
    group = _origin_quantum(n,k)
    if (not origins and group != 1 or width < 2 or context < max(3,group+1)
            or pages < (2+size-1)//size + (3+size-1)//size):
        return 0
    if any(type(v) is not int or v < 1 for v in (chunk, work)):
        raise ValueError("cut Down requires the live Prefill limits")
    limit = min(width-1, (work-1)//group)
    if chunk < group or limit < 1:
        return 0
    def cost(prompt):
        return 1 + prompt//size
    base, extra = cost(group), cost(group+1)-cost(group)
    best = owners = 0
    for last_cut in (0,1):
        # x cuts among u predecessors. Require 1 <= x+last_cut <= u.
        available = pages - cost(1+last_cut)
        min_cuts = 1-last_cut
        top = min(limit, (available-min_cuts*extra)//base)
        if top < 1 or min_cuts and context < group+2:
            continue
        owners = max(owners, top+1)
        if context < group+2:
            best = max(best, top+1+last_cut)
            continue
        # Before the crossing the bound grows by two per predecessor.
        # Afterwards extra=1 and a predecessor displaces at least one cut.
        pivot = (available + last_cut*extra)//(base+extra)
        for u in (min(pivot,top),min(pivot+1,top)):
            cuts = u-last_cut
            if extra:
                cuts = min(cuts, available-u*base)
            if u >= 1 and cuts >= min_cuts:
                best = max(best, u+1+cuts+last_cut)
    if not best:
        return 0
    from .input_bmm import projection_geometry
    projection_geometry(k, {"down_proj":(n,)})
    max_rows = min(work, owners*min(chunk, context-1), pages*size-2)
    max_prompt = min(context-1, (pages-cost(1))*size-1)
    if max(max_rows, max_prompt) >= 2**31:
        raise ValueError("out-of-range cut Down geometry")
    return best


def _shape_count(limit, work, size, pages):
    """Maximum distinct complete owner lengths, including a true one-row owner."""
    low, high = 0, limit
    while low < high:
        t = (low + high + 1)//2
        # Each j-token prompt needs ceil((j+1)/size) = 1 + floor(j/size)
        # physical pages, with one reserved output.
        whole, tail = divmod(t, size)
        needed = t + size*whole*(whole-1)//2 + whole*(tail+1)
        if needed <= pages and t*(t+1)//2 <= work:
            low = t
        else:
            high = t-1
    return low


def prepare(local, *, final, fusions, max_batch_size, page_count, page_size, max_context_tokens,
            decode_input_bmm, decode_head_bmm, decode_o_lt, decode_down_warp, logical_graph=False,
            logical_head=False, fragment_head=False, vector_head=False, logical_qkv=False, math_policy=None,
            prefill_chunk_tokens=None, max_work_item_tokens=None):
    """Cost all reachable multi-owner projections before any library setup."""
    if (any(type(n) is not int or n <= 0 for n in (max_batch_size, page_count, page_size, max_context_tokens))
            or any(type(b) is not bool for b in (final, decode_input_bmm, decode_head_bmm,
                                                 decode_o_lt, decode_down_warp, logical_graph, logical_head,
                                                 fragment_head, vector_head, logical_qkv))):
        raise ValueError("invalid projection preparation limits")
    # An owner has a non-empty prompt and exclusive KV pages. Decode
    # appends at least one more row and must still have an output slot.
    width = min(max_batch_size, page_count)
    owner_capacity = min(width, page_count // ((2 + page_size - 1)//page_size))
    decode = owner_capacity
    if max_context_tokens < 3:
        decode = 0
    if logical_head and not (logical_graph and final and decode_down_warp and decode_head_bmm
                             and "final_head" not in fusions):
        raise ValueError("incompatible logical Head preparation")
    if fragment_head and not logical_head:
        raise ValueError("fragment plans require the logical Head")
    if vector_head and not (final and logical_graph and decode_down_warp and "final_head" in fusions
                            and not decode_head_bmm and not logical_head):
        raise ValueError("incompatible vector Head preparation")
    from tools.t08_controls import ENDPOINT_POLICIES, MIXED_POLICIES, OWNER_INPUT_POLICIES, SHARED_POLICIES
    g = local.geometry
    from tools.t08_controls import CUT_DOWN_POLICIES, REDUCTION_POLICIES
    down_queries = down_cap_bytes = 0
    if logical_graph and decode_down_warp and math_policy in CUT_DOWN_POLICIES:
        origins = math_policy in REDUCTION_POLICIES
        down_queries = _cut_down_bound(width, max_context_tokens, prefill_chunk_tokens,
                                       max_work_item_tokens, page_size, page_count, g, origins=origins)
        if origins:
            down_cap_bytes = down_queries * DOWN_CAP_BYTES
    head_extra = head_count = mixed = checks = input_owners = 0
    if (math_policy in OWNER_INPUT_POLICIES and decode_input_bmm and not fusions
            and max_context_tokens >= 2 and width > 1):
        # Each complete prompt consumes one or more rows plus an output
        # reservation. It does not require a later Decode step to be reachable.
        if any(type(q) is not int or q < 1 for q in (max_work_item_tokens, prefill_chunk_tokens)):
            raise ValueError("full input projection needs the live Prefill bounds")
        owners = min(owner_capacity, max_work_item_tokens)
        if owners > 1:
            from .input_bmm import groups, projection_geometry
            projection_geometry(g.hidden_size, groups(g, ()))
            rows = min(max_work_item_tokens, owners*min(max_context_tokens-1, prefill_chunk_tokens),
                       page_count*page_size-2)
            if rows >= 2**31:
                raise ValueError("out-of-range complete input geometry")
            input_owners = owners
    if logical_head and math_policy in ENDPOINT_POLICIES:
        if (fragment_head or any(type(q) is not int or q < 1
                                for q in (max_work_item_tokens,prefill_chunk_tokens))):
            raise ValueError("full Head needs the live Prefill bounds")
        # A complete prompt reserves at least one output position per
        # owner. Unlike Decode, it need not also reserve a second output.
        owner_limit = min(owner_capacity, max_work_item_tokens)
        logical_head = owner_limit > 1 and max_context_tokens >= 2
        if logical_head:
            from .input_bmm import projection_geometry
            projection_geometry(g.hidden_size, {"lm_head":(g.vocab_size,)})
            # An endpoint-only alternative is reachable for a diagnostic
            # full Head only when all its owners can have further rows.
            multiple = min(width,max_work_item_tokens//2,page_count // ((3+page_size-1)//page_size))
            distinct = multiple > 1 and max_context_tokens >= 3 and prefill_chunk_tokens >= 2
            if (math_policy in MIXED_POLICIES and prefill_chunk_tokens >= 2 and max_context_tokens >= 3
                    and vector_pitch(g.vocab_size, g.hidden_size)):
                # One strict subset needs two prompt positions plus a
                # reserved output. Each other owner needs at least two.
                remaining = page_count - (3 + page_size - 1)//page_size
                bound = min(width, max_work_item_tokens-1, 1+remaining//((2+page_size-1)//page_size))
                if bound > 1:
                    mixed = bound
                    if math_policy in SHARED_POLICIES:
                        # Each proper M plus M=1 is checked once. The smallest
                        # group with t distinct lengths has lengths 1..t.
                        checks = _shape_count(min(bound, max_context_tokens-1, prefill_chunk_tokens),
                                              max_work_item_tokens, page_size, page_count)
            # Temporary layouts are used serially. The selected result
            # is held across checks. Charge each small host receipt.
            head_extra = 3 if distinct or mixed else 0
            head_count = max(owner_limit, multiple+1 if distinct else 0, mixed+1)
            rows = owner_limit
            if distinct or mixed:
                rows = max(rows,min(max_work_item_tokens,
                                    max(multiple, mixed)*min(max_context_tokens-1,prefill_chunk_tokens),
                                    page_count*page_size-2))
            if rows >= 2**31:
                raise ValueError("out-of-range full Head geometry")
    else:
        logical_head = logical_head and decode > 1
        if logical_head:
            head_extra = 5 if fragment_head else 3
            head_count = width+1
    from tools.t08_controls import MMA_POLICIES, PARTITION_POLICIES
    stages = selection = 0
    if (math_policy in MMA_POLICIES and final and logical_graph and decode_down_warp
            and "final_head" in fusions and not decode_head_bmm):
        stages = _stage_bound(local, owner_capacity, max_context_tokens, prefill_chunk_tokens,
                              max_work_item_tokens)
        if stages and math_policy in PARTITION_POLICIES:
            selection = _selection_bound(max_batch_size, max_context_tokens, prefill_chunk_tokens,
                                         max_work_item_tokens, page_size, page_count)
    fragment_head = fragment_head and logical_head
    vector_head = vector_head and decode > 0
    lookups = int(vector_head)
    if vector_head:
        from tools.t08_controls import DECODE_GRAPH_POLICIES, VECTOR_POLICIES
        if math_policy is not None and math_policy not in DECODE_GRAPH_POLICIES:
            raise ValueError("unrecognized cooperative Head generation")
        if (math_policy is None or math_policy in VECTOR_POLICIES) and vector_pitch(g.vocab_size, g.hidden_size):
            lookups += 1
    if decode > 1 and decode_down_warp:
        from .down_warp import validate_geometry
        validate_geometry(g, range(1, decode + 1))

    domains, tiles = [], ()
    if decode > 1 and (decode_input_bmm or decode_head_bmm and final or decode_o_lt):
        from .input_bmm import groups, head_layout, projection_geometry
        if decode >= 2**31:
            raise ValueError("out-of-range Decode width")
        if decode_input_bmm:
            domains.append((g.hidden_size, groups(g, fusions)))
        if decode_head_bmm and final:
            tile, _ = head_layout(local)
            tiles = tuple(n for n in (tile, g.vocab_size % tile) if n)
            domains.append((g.hidden_size, {n: (n,) for n in tiles}))
        if decode_o_lt:
            domains.append((g.num_attention_heads * g.head_dim, {"o_proj": (g.hidden_size,)}))
        for k, operations in domains:
            projection_geometry(k, operations)

    # One algorithm query per distinct logical width *within* a live
    # domain. Merged projections still own one physical layout triple.
    calls = sum(len({n for members in ops.values() for n in members}) for _, ops in domains)
    streams = workspace = 0
    if logical_qkv:
        if not decode_input_bmm or fusions or fragment_head or vector_head or decode == 0:
            raise ValueError("incompatible partial projection budget")
        from .input_bmm import projection_geometry
        projection_geometry(g.hidden_size, {"q":(g.num_attention_heads*g.head_dim,),
                                            "kv":(g.num_key_value_heads*g.head_dim,)})
    if (logical_graph and width > 1) or logical_qkv or input_owners:
        # Complete inputs, partial QKV and output projections use the same
        # lanes in program order. No sum of simultaneous workspaces.
        streams = width if logical_graph or logical_qkv else input_owners
        from .grouped_projection import WORKSPACE_PER_STREAM
        if streams >= 2**31:
            raise ValueError("out-of-range logical projection width")
        workspace = streams * WORKSPACE_PER_STREAM
    elif vector_head or stages:
        # Keep a capture stream/event and one private lane. No single-owner
        # graph is submitted and the inspection admits only zero scratch.
        streams = 1
    return Preparation(decode, streams, len(domains), sum(len(ops) for _,ops in domains),
                       tiles, calls, workspace, logical_head, fragment_head, vector_head, logical_qkv, lookups,
                       head_extra, head_count, mixed, checks, input_owners, stages, selection, down_queries, down_cap_bytes)
