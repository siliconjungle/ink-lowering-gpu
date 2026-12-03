# Ink GPU lowering

Literal WGSL emission and WebGPU/wgpu device adapters for Ink's checked pure programs. `gpu::lower(&CheckedModule)` returns a manifest and shader artifacts. It performs capability checks, without selecting optimisation laws, assembling CPU fallback, invoking toolchains or scheduling mixed targets.

`shaders/` owns stable filter/reduction primitives. `devices/` owns buffer allocation, uploads, dispatch, pipelines, validation, device loss and readback for the versioned scalar and packed compute runtime ABIs. Browser adapters expose `createDevice`; native adapters are included as a device module in generated projects. Host scheduling, saved-model selection, Wasm/native C fallback and bundle assembly live in [ink-runtime](https://github.com/siliconjungle/ink-runtime). This package pins the semantic core and ink-abi. Shader emission is independent; recursive host lanes reuse literal Rust and JavaScript representation emission. Runtime owns orchestration.

Supported scalar kernels use u32 map/filter followed by sum/count; unsupported functions retain a CPU artifact through runtime orchestration. Packed compute supports multiple typed arrays, vector/record layouts, indexed reads and bounded loops. Literal packed stage graphs additionally support materialized map/indexed map/filter/zip/concat/scan stages and ordered scalar sum/count/fold/lookup consumers. Map/indexed/zip nodes run in parallel. Integer scan/sort/sum and any-type filter/concat nodes carry parallel multi-pass schedules (`src/parallel.rs`: three-level block scan, stable LSD radix sort, grid-stride sums, flag-scan-scatter filter, copy concat) as manifest data; f32 sums, folds and counts keep one ordered invocation. List length headers remain resident between stages, including across mixed function pipelines; buffers are reused across requested iterations. Fold execution visits elements last-to-first and sum visits first-to-last without tree reassociation. Collection stages remain separate. Pure scalar statements and acyclic helper calls may share one scalar stage; the existing statement emitter retains ordered argument/let bindings, lexical scope, raw float transport and integer-lane arithmetic. A bounded transitive scan excludes collection work; unsupported larger statements retain the staged attempt or CPU fallback. This changes scheduling, not algebra or reduction order.

Direct-shader descriptors retain their fast path; optional graph descriptors allow complete mixed graph execution. Browser and native graph feedback preserve type/capacity bounds through simultaneous device snapshots, including aliased identity outputs; growing feedback falls back. Integer sort is a radix schedule (the literal quadratic rank sort remains only inside per-element direct shaders). Unsupported collection forms explicitly fall back. Bounded known helper traversal preserves argument evaluation and lexical scopes. Packed float operations use integer-lane binary32 arithmetic, preserving source operation order, gradual underflow and canonical arithmetic NaNs. Browser and native adapters report actual upload/readback/dispatch/peak resident buffer bytes, including internal list headers. Unsupported primitives remain on CPU. Transport and negation retain float payload bits; cross-target tests remain regression evidence rather than a shader correctness proof.

The checker, literal C/WGSL emission, packed ABI, shader primitives, driver and target toolchains remain trusted. No end-to-end backend correctness proof or all-device performance guarantee is claimed. See Ink's `docs/gpu-backend.md` and `docs/gpu-compute.md` for supported semantics and limits.

Current complete execution coverage, GPU exclusions and integration evidence are documented in the [lowering parity contract](https://github.com/siliconjungle/ink-lang/blob/main/docs/lowering-parity.md).
Eligible flat 32-bit array kernels include composed map/filter/zip, inclusive integer scan, stable rank sort, lazy list choice and bounded list repeat. These literal algorithms have work/expansion admission limits and can select CPU. Device buffers carry actual length through resident pipelines.

When literal collection work has a supported stage graph, emission selects that eager graph rather than a quadratic per-output direct traversal. Unsupported graph forms can retain the bounded direct shader path; direct list transport uses `ink-gpu-list-v3` headers.

Packed device adapters (browser and native) keep resident sessions owned by
the runtime host: `open` uploads once, `advance` runs iterations in bounded
command buffers with no readback, `read` returns whole values, a length, a slice
or a two-pass device reduction (`reduceShader`), `write` replaces an input or
the carried feedback value, and `view` exposes the current buffer for a
renderer on a caller-supplied device. Fixed-input `capture(plan)` remains for
feedback-free repeated runs and allocates nothing after setup. Dynamic list
lengths stay in headers. Host-owned serialization and close/device-loss
boundaries remain explicit. `tests/parallel.rs` validates every emitted and
browser-generated shader with naga.

Private scalar buffers use fixed capacity 64, with bounded construction/push, split/rejoin, mapping and stopping loops. Complementary split provenance bounds dynamic rejoining; growing loop bounds and oversized independent appends explicitly fall back. See `tests/temporary_bounds.rs` and `tests/device_graph.mjs`.

All targets consume [ink-abi](https://github.com/siliconjungle/ink-abi) for shared
type/layout contracts. Early termination, owned-buffer transforms and helper
unfolding are checked database choices. The backend emits the resulting general
operations literally; it does not infer those transformations from source patterns.


Legacy browser readback strips its internal list header with a subview of the
already-owned host word buffer before decoding. The initial mapped-to-owned
readback copy and the public owned result remain required. Complete and prepared
results survive readback unmap, caller mutation, subsequent runs and close; this
does not expose a borrowed device view or claim zero-copy public outputs. Run
`node tests/device_graph.mjs` for poison-on-unmap and retained-output coverage.

Packed browser adapters also accept a supplied ABI `numericDestination` codec.
`read({step,into:typedArray})` validates the dtype and copies complete flat numeric
List words directly from mapped readback into caller-owned storage before unmap.
No borrowed view escapes and no intermediate owned word/Number array is needed.
Graph headers retain actual-length checks; direct steps retain fixed capacities.
Existing whole-value reads and staging-buffer reuse remain unchanged. This is a
literal transport mechanism, with no shader or arithmetic rewrite.

Packed browser adapters provide `copyFrom(target, plan, input, source,
sourcePlan, stepIndex)` for resident List composition. Identical descriptors
and conservative source/destination capacities are required. The actual List
header and bounded payload copy on the same GPU queue with no host readback;
later source mutation or close cannot change that snapshot. Feedback destinations
follow the same carried-value/owed-publication rules as ordinary writes. Vector
and record strides use the shared packed layout. This supplies no algebraic
fusion or profitable placement policy. Browser runtime owns opaque session
identity, serialization and CPU/cross-backend transport.

## License

Project code and documentation are [MIT licensed](LICENSE). Third-party dependencies,
vendored projects and research data retain their own licenses and notices.

Literal list constructors have a fixed compile-time capacity; `take` and `drop`
retain input capacity bounds and write their clipped logical length. Collection
views inside callbacks preserve indices and order. Packed payload offsets are
constructed structurally so reads in an index expression retain their own offset.
These are literal operations, not hash recognition, fusion or reassociation.
The literal-graph fixture includes empty, oversized and nested slices; its oracle
frames can be exported with `INK_GPU_GRAPH_EXPORT` for actual-device validation.

Function-local immutable list constructors can materialize into private WGSL
arrays and cross scalar helpers, loops and captures without repeated constructor
evaluation. Their cumulative per-shader allocation bound is 4096 words, including
WGSL vector/record padding. Unsupported layouts or exhausted bounds keep CPU
execution. Supported lazy list choices have one literal graph stage with a maximum
input-derived capacity and a separately selected logical length. Filtering, scans
and sorting inside such control retain the existing bounded direct-shader path;
graph wrapping cannot remove its work limits. These mechanisms enable the authored
244-parameter source-gradient/Adam resident training consumer in Ink, without
recognizing networks, optimizers or differentiation-generated helper names.
## Device compiler capacity

`compute::lower` and `compute::lower_entry` preserve the default fused scalar
implementation. A target profile can supply an explicit compiler capacity through
`compute::lower_with_limits` or `compute::lower_entry_with_limits`:

```rust
let limits = compute::ComputeLimits {
    max_grouped_scalar_float_ops: Some(64),
};
let emitted = compute::lower_entry_with_limits(&checked, entry, limits)?;
```

The bound counts statically emitted software binary32 work. Larger scalar groups
retry the existing ordered graph decomposition at eager call and binding
boundaries. Intermediate values retain their packed raw-bit ABI; operations and
their order stay unchanged. Lazy arms remain inside their branch. If a supported
decomposition does not fit, lowering reports the existing CPU fallback rather
than evaluating an unselected arm. Fixed expression, stage and traversal limits
are unchanged. Integer groups retain their existing shader bytes.

Capacity is separate from profitability. More stages can avoid device compiler
failures while increasing dispatch cost. This API does not automatically select
a limit, prove an arithmetic rewrite, or establish a profitable device plan.
Target-profile integration and whole-application performance acceptance are
separate gates.


The generic `gpu::lower_with_limits` entry point carries the same target-owned
`compute::ComputeLimits` into packed lowering; ordinary `gpu::lower` and compute
entry points keep the default fused output. An explicitly specified budget must
be positive. This bound applies to grouped scalar software-float work, rather
than dynamic iteration counts or every kind of GPU stage. Runtime/distribution
controls can propagate it into complete-module device closures. No source-name,
shader hash, platform name or measurement grants rewrite authority.
