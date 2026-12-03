//! Literal collection stages and grouped scalar statements. No algebraic rewrite
//! or reduction reassociation.
use super::*;
#[derive(Clone)]
struct Ref {
    id: Value,
    ty: Type,
}
type GraphEnv = BTreeMap<String, Ref>;
struct Graph<'a> {
    p: &'a Program,
    declarations: &'a str,
    index: usize,
    nodes: Vec<Value>,
    shaders: BTreeMap<String, String>,
    remaining: usize,
    depth: usize,
    alias: usize,
    float_work_limit: Option<usize>,
}

pub(super) fn load_list(t: &Type, buf: &str, index: &str, p: &Program) -> LangResult<String> {
    // Offset only the loaded payload, never reads inside the index expression.
    super::load_list(t, buf, index, p)
}
fn scalar_result(t: &Type) -> bool {
    !matches!(t, Type::List(_))
}
fn leaf(t: &Type) -> &Type {
    if let Type::List(t) = t {
        t
    } else {
        t
    }
}
fn has_collection(e: &Expr, p: &Program) -> bool {
    match e {
        Expr::Method(..) => true,
        Expr::Call(n, a) => {
            ["sum", "count", "foldr", "foldl"].contains(&n.as_str())
                || p.functions.iter().any(|f| {
                    &f.name == n && (matches!(f.result, Type::List(_)) || contains_method(&f.body))
                })
                || a.iter().any(|x| has_collection(x, p))
        }
        Expr::Let(_, _, x, b) | Expr::Binary(_, x, b) => {
            has_collection(x, p) || has_collection(b, p)
        }
        Expr::Neg(x) | Expr::Field(x, _) => has_collection(x, p),
        Expr::Record(_, fs) => fs.iter().any(|(_, x)| has_collection(x, p)),
        _ => false,
    }
}
fn contains_method(e: &Expr) -> bool {
    match e {
        Expr::Method(..) => true,
        Expr::Call(n, a) => {
            ["sum", "count", "foldr", "foldl"].contains(&n.as_str()) || a.iter().any(contains_method)
        }
        Expr::Let(_, _, x, b) | Expr::Binary(_, x, b) => contains_method(x) || contains_method(b),
        Expr::Neg(x) | Expr::Field(x, _) | Expr::Lambda(_, x) => contains_method(x),
        Expr::Record(_, fs) => fs.iter().any(|(_, x)| contains_method(x)),
        _ => false,
    }
}
fn free_vars(
    e: &Expr,
    bound: &mut std::collections::BTreeSet<String>,
    out: &mut std::collections::BTreeSet<String>,
) {
    out.extend(
        ink_core::analysis::free_variables(e)
            .into_iter()
            .filter(|n| !bound.contains(n)),
    );
}

// Only group expressions with no collection work, including through callees.
// This is target scheduling, not an equality or a license to skip evaluation.
// The existing statement emitter still binds arguments/lets in source order.
fn scalar_statements(e: &Expr, p: &Program) -> bool {
    let mut pending = vec![e];
    let mut callees = std::collections::BTreeSet::new();
    let mut remaining = 10000usize;
    while let Some(e) = pending.pop() {
        if remaining == 0 {
            return false;
        }
        remaining -= 1;
        match e {
            Expr::Method(..) => return false,
            Expr::Call(n, _) => {
                if ["list", "length", "sum", "count", "foldr", "foldl", "fold_until"]
                    .contains(&n.as_str())
                {
                    return false;
                }
                if callees.insert(n.as_str()) {
                    if let Some(f) = p.functions.iter().find(|f| &f.name == n) {
                        if matches!(f.result, Type::List(_)) {
                            return false;
                        }
                        pending.push(&f.body);
                    }
                }
            }
            _ => {}
        }
        pending.extend(ink_core::analysis::children(e));
    }
    true
}

impl Graph<'_> {
    fn types(env: &GraphEnv) -> check::Env {
        env.iter().map(|(n, r)| (n.clone(), r.ty.clone())).collect()
    }
    fn alias(&mut self, r: Ref, env: &mut GraphEnv) -> Expr {
        let n = loop {
            let n = format!("ink_graph_value_{}", self.alias);
            self.alias += 1;
            if !env.contains_key(&n) {
                break n;
            }
        };
        env.insert(n.clone(), r);
        Expr::Var(n)
    }
    fn walk(&mut self, e: &Expr, env: &GraphEnv, want: Option<&Type>) -> LangResult<Ref> {
        if self.remaining == 0 || self.depth >= 24 {
            return Err("literal graph traversal budget exceeded".into());
        }
        self.remaining -= 1;
        self.depth += 1;
        let result = self.walk_inner(e, env, want);
        self.depth -= 1;
        result
    }
    fn walk_inner(&mut self, e: &Expr, env: &GraphEnv, want: Option<&Type>) -> LangResult<Ref> {
        let ty = check::infer_context(e, &Self::types(env), self.p, want)?;
        if let Expr::Var(n) = e {
            return env.get(n).cloned().ok_or("unknown graph binding".into());
        }
        if !matches!(ty, Type::List(_)) && scalar_statements(e, self.p) {
            // Scalar node construction is transactional: it publishes neither
            // shaders nor nodes until statement emission succeeds. Retain the
            // ordinary staged path when a larger statement exceeds its bounds.
            if let Ok(value) = self.node("scalar", &ty, env, vec![], Some(e), None, None) {
                return Ok(value);
            }
        }
        if let Expr::Let(n, annotation, x, b) = e {
            let xt = check::infer_context(x, &Self::types(env), self.p, annotation.as_deref())?;
            let v = self.walk(x, env, Some(&xt))?;
            let mut local = env.clone();
            local.insert(n.clone(), v);
            return self.walk(b, &local, Some(&ty));
        }
        if let Expr::Call(n, args) = e {
            if n == "list" {
                return self.node("list", &ty, env, vec![], Some(e), None, None);
            }
            if let Some(f) = self.p.functions.iter().find(|f| &f.name == n).cloned() {
                let mut local = GraphEnv::new();
                for ((name, t), arg) in f.params.iter().zip(args) {
                    local.insert(name.clone(), self.walk(arg, env, Some(t))?);
                }
                return self.walk(&f.body, &local, Some(&f.result));
            }
            if n == "sum" {
                if let Some(fused) = self.fused_sum(&args[0], env, &ty)? {
                    return Ok(fused);
                }
            }
            if ["sum", "count", "foldr", "foldl"].contains(&n.as_str()) {
                let list_ty = if n == "sum" {
                    Some(Type::List(Box::new(ty.clone())))
                } else {
                    None
                };
                let src = self.walk(&args[0], env, list_ty.as_ref())?;
                let mut local = env.clone();
                self.alias(src.clone(), &mut local);
                let mut initial = None;
                if n == "foldr" || n == "foldl" {
                    let r = self.walk(&args[1], env, Some(&ty))?;
                    initial = Some(self.alias(r, &mut local));
                }
                return self.node(
                    n,
                    &ty,
                    &local,
                    vec![src],
                    None,
                    initial.as_ref(),
                    args.get(2),
                );
            }
        }
        if let Expr::Method(xs, n, args) = e {
            if [
                "map",
                "map_indexed",
                "filter",
                "zip",
                "concat",
                "scan",
                "sort", "take", "drop",
            ]
            .contains(&n.as_str())
            {
                let src = self.walk(
                    xs,
                    env,
                    if ["filter", "concat", "scan", "sort", "take", "drop"].contains(&n.as_str()) {
                        Some(&ty)
                    } else {
                        None
                    },
                )?;
                let mut local = env.clone();
                self.alias(src.clone(), &mut local);
                let mut inputs = vec![src];
                if n == "zip" || n == "concat" {
                    let other =
                        self.walk(&args[0], env, if n == "concat" { Some(&ty) } else { None })?;
                    self.alias(other.clone(), &mut local);
                    inputs.push(other);
                }
                if n == "take" || n == "drop" {
                    return self.node(n, &ty, &local, inputs, None, args.first(), None);
                }
                let callback = if n == "zip" {
                    args.get(1)
                } else {
                    args.first()
                };
                return self.node(n, &ty, &local, inputs, None, None, callback);
            }
        }
        if matches!(ty, Type::List(_)) {
            if heavy(e, self.p, &Self::types(env), &ty) > 0 {
                return Err("literal graph collection control retains bounded direct-shader work; CPU fallback".into());
            }
            // Keep lazy list control inside one literal shader. Eagerly staging
            // both arms would change evaluation; an input-derived capacity is
            // only an allocation bound, never the selected logical length.
            return self.node("literal", &ty, env, vec![], Some(e), None, None);
        }
        let mut local = env.clone();
        let expression = self.lift(e, &mut local, Some(&ty))?;
        self.node("scalar", &ty, &local, vec![], Some(&expression), None, None)
    }
    // Extract eager collection dependencies, leaving primitive scalar grouping
    // and lazy scalar branch evaluation to the existing statement emitter.
    fn lift(&mut self, e: &Expr, env: &mut GraphEnv, want: Option<&Type>) -> LangResult<Expr> {
        let ty = check::infer_context(e, &Self::types(env), self.p, want)?;
        match e {
            Expr::Let(..) => {
                let r = self.walk(e, env, Some(&ty))?;
                Ok(self.alias(r, env))
            }
            Expr::Call(n, _)
                if ["sum", "count", "foldr", "foldl"].contains(&n.as_str())
                    || self.p.functions.iter().any(|f| &f.name == n) =>
            {
                let r = self.walk(e, env, Some(&ty))?;
                Ok(self.alias(r, env))
            }
            Expr::Method(xs, n, a) if n == "at_or" => {
                let r = self.walk(xs, env, None)?;
                let x = self.alias(r, env);
                Ok(Expr::Method(
                    Box::new(x),
                    n.clone(),
                    vec![self.lift(&a[0], env, Some(&Type::U32))?, {
                        if has_collection(&a[1], self.p) {
                            return Err("lazy collection fallback requires control-flow graph; CPU fallback".into());
                        }
                        a[1].clone()
                    }],
                ))
            }
            Expr::Binary(op, a, b) => {
                if (op == "&&" || op == "||") && has_collection(b, self.p) {
                    return Err(
                        "lazy collection branches require control-flow graphs; CPU fallback".into(),
                    );
                }
                let ot = if check::is_number(&ty) {
                    ty.clone()
                } else {
                    check::hint(a, &Self::types(env), self.p)
                        .or_else(|| check::hint(b, &Self::types(env), self.p))
                        .unwrap_or(Type::Bool)
                };
                Ok(Expr::Binary(
                    op.clone(),
                    Box::new(self.lift(a, env, Some(&ot))?),
                    Box::new(if op == "&&" || op == "||" {
                        b.as_ref().clone()
                    } else {
                        self.lift(b, env, Some(&ot))?
                    }),
                ))
            }
            Expr::Neg(x) => Ok(Expr::Neg(Box::new(self.lift(x, env, Some(&ty))?))),
            Expr::Field(x, n) => Ok(Expr::Field(Box::new(self.lift(x, env, None)?), n.clone())),
            Expr::Call(n, a) if n == "choose" => {
                if has_collection(&a[1], self.p) || has_collection(&a[2], self.p) {
                    return Err(
                        "lazy collection branches require control-flow graphs; CPU fallback".into(),
                    );
                }
                Ok(Expr::Call(
                    n.clone(),
                    vec![
                        self.lift(&a[0], env, Some(&Type::Bool))?,
                        a[1].clone(),
                        a[2].clone(),
                    ],
                ))
            }
            // Remaining scalar forms (repeat, quotient, records, constructors)
            // are emitted literally. Nested collection reductions inside those
            // unsupported shapes cause an explicit fallback, never fusion.
            _ => Ok(e.clone()),
        }
    }
    /// Multi-pass parallel schedules for stages that a single GPU thread
    /// used to run: integer scans and sums, stable filters, integer sorts
    /// and concatenation. Float scans and sums keep their ordered serial
    /// stage (source evaluation order is part of their meaning).
    #[allow(clippy::too_many_arguments)]
    /// An integer sum over map/filter stages with at least one filter: one
    /// parallel reduction whose first pass evaluates the stages for each
    /// element and adds the elements every filter keeps, instead of a
    /// compaction schedule per filter and a node per map. Integer sums wrap
    /// exactly, so the result equals the ordered sum. Anything this cannot
    /// emit keeps the staged graph.
    fn fused_sum(&mut self, e: &Expr, env: &GraphEnv, ty: &Type) -> LangResult<Option<Ref>> {
        use parallel::Kind;
        let kind = match ty {
            Type::U32 => Kind::U32,
            Type::I32 => Kind::I32,
            Type::U64 => Kind::U64,
            _ => return Ok(None),
        };
        let types = Self::types(env);
        let whole = Type::List(Box::new(ty.clone()));
        let mut stages = vec![];
        let mut source = e;
        while let Expr::Method(xs, n, args) = source {
            if !matches!(n.as_str(), "map" | "filter") || args.len() != 1 || !matches!(args[0], Expr::Lambda(..)) {
                break;
            }
            let list = check::infer_context(source, &types, self.p, if std::ptr::eq(source, e) { Some(&whole) } else { None })?;
            let input = check::infer_context(xs, &types, self.p, if n == "filter" { Some(&list) } else { None })?;
            let (Type::List(out), Type::List(input)) = (list, input) else { return Ok(None) };
            stages.push((n.as_str(), &args[0], *input, *out));
            source = xs;
        }
        if !stages.iter().any(|(n, ..)| *n == "filter") {
            return Ok(None);
        }
        stages.reverse();
        let (nodes, shaders, remaining, depth, alias) =
            (self.nodes.len(), self.shaders.clone(), self.remaining, self.depth, self.alias);
        match self.fused_sum_node(source, env, &stages, ty, kind) {
            Ok(r) => Ok(Some(r)),
            Err(_) => {
                self.nodes.truncate(nodes);
                self.shaders = shaders;
                (self.remaining, self.depth, self.alias) = (remaining, depth, alias);
                Ok(None)
            }
        }
    }
    fn fused_sum_node(&mut self, source: &Expr, env: &GraphEnv, stages: &[(&str, &Expr, Type, Type)], ty: &Type, kind: parallel::Kind) -> LangResult<Ref> {
        let src = self.walk(source, env, Some(&Type::List(Box::new(stages[0].2.clone()))))?;
        if self.nodes.len() >= 64 {
            return Err("literal graph stage budget exceeded".into());
        }
        let mut needed = std::collections::BTreeSet::new();
        for (_, callback, ..) in stages {
            free_vars(callback, &mut std::collections::BTreeSet::new(), &mut needed);
        }
        let mut refs = vec![src.clone()];
        let mut bindings = Env::new();
        for (name, r) in env {
            if !needed.contains(name) {
                continue;
            }
            let i = if let Some(i) = refs.iter().position(|v| v.id == r.id) {
                i
            } else {
                refs.push(r.clone());
                refs.len() - 1
            };
            let carrier = if matches!(r.ty, Type::List(_)) { i.to_string() } else { load(&r.ty, &format!("a{i}"), "0u", self.p)? };
            bindings.insert(name.clone(), (carrier, r.ty.clone()));
        }
        let mut em = Emitter {
            p: self.p,
            lines: String::new(),
            next: 0,
            budget: 100000,
        float_work: 0,
            depth: 0,
            views: vec![],
            local_lists: BTreeMap::new(),
            private: Default::default(),
            buffers: BTreeMap::new(),
        };
        let mut value = load_list(&stages[0].2, "a0", "i", self.p)?;
        let mut closing = String::new();
        for (n, callback, input, out) in stages {
            let Expr::Lambda(a, body) = callback else { return Err("stage needs lambda".into()) };
            let mut scope = bindings.clone();
            scope.insert(a.clone(), (value.clone(), input.clone()));
            if *n == "map" {
                let v = em.scalar(body, &scope, out)?;
                value = em.bind(out, &v)?;
            } else {
                let keep = em.scalar(body, &scope, &Type::Bool)?;
                em.line(format!("if({keep}){{"));
                closing.push('}');
            }
        }
        let contribution = if *ty == Type::U64 { format!("vec2<u32>(({value}).lo,({value}).hi)") } else { value };
        em.line(format!("acc=kadd(acc,{contribution});{closing}"));
        let id = self.nodes.len();
        let tag = format!("graph-{}-{id}", self.index);
        let schedule = parallel::sum_mapped(&tag, kind, self.declarations, refs.len(), &em.lines);
        for pass in &schedule.passes {
            self.shaders.insert(pass.name.clone(), pass.code.clone());
        }
        let mut node = json!({"id":id,"op":"sum","args":refs.iter().map(|r|r.id.clone()).collect::<Vec<_>>(),"arg_types":refs.iter().map(|r|desc(&r.ty,self.p)).collect::<LangResult<Vec<_>>>()?,"result":desc(ty,self.p)?,"capacity":{"kind":"one","args":[]},"shader":Value::Null,"workgroup_size":256,"ordered":false,"parallel":true});
        node["schedule"] = schedule.descriptor();
        self.nodes.push(node);
        Ok(Ref { id: json!({"node": id}), ty: ty.clone() })
    }
    fn parallel(
        &mut self,
        op: &str,
        ty: &Type,
        et: &Type,
        refs: &[Ref],
        slots: &[usize],
        em: &mut Emitter,
        decl: &mut String,
        bindings: &Env,
        callback: Option<&Expr>,
    ) -> LangResult<Option<Ref>> {
        use parallel::Kind;
        let kind = match et {
            Type::U32 => Some(Kind::U32),
            Type::I32 => Some(Kind::I32),
            Type::U64 => Some(Kind::U64),
            _ => None,
        };
        let id = self.nodes.len();
        let tag = format!("graph-{}-{id}", self.index);
        let schedule = match (op, kind) {
            ("scan", Some(k)) => parallel::scan_list(&tag, k, slots[0]),
            ("sort", Some(k)) => parallel::sort_list(&tag, k, slots[0]),
            ("sum", Some(k)) => parallel::sum_list(&tag, k, slots[0]),
            ("concat", _) => parallel::concat_lists(&tag, slots[0], slots[1], lanes(et, self.p, true)?),
            ("filter", _) => {
                let Expr::Lambda(a, b) = callback.ok_or("stage callback missing")? else {
                    return Err("stage needs lambda".into());
                };
                let src = format!("a{}", slots[0]);
                let source = &refs[slots[0]];
                let mut local = bindings.clone();
                local.insert(
                    a.clone(),
                    (load_list(leaf(&source.ty), &src, "i", self.p)?, leaf(&source.ty).clone()),
                );
                let v = em.scalar(b, &local, &Type::Bool)?;
                let mut code = decl.clone();
                code.push_str(&format!(
                    "@group(0) @binding({}) var<storage,read_write> flags:array<u32>;\n@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid:vec3<u32>){{\nlet size={src}[0];let i=gid.x;if(i<size){{\n{}\nflags[i]=select(0u,1u,{v});\n}}\n}}",
                    refs.len(),
                    em.lines
                ));
                let predicate = parallel::Pass {
                    name: format!("{tag}-flags.wgsl"),
                    code,
                    bind: (0..refs.len()).map(|k| json!({"arg": k})).collect(),
                    groups: "b1",
                };
                parallel::filter_list(&tag, predicate, slots[0], lanes(et, self.p, true)?)
            }
            _ => return Ok(None),
        };
        for pass in &schedule.passes {
            self.shaders.insert(pass.name.clone(), pass.code.clone());
        }
        let capacity = if scalar_result(ty) {
            json!({"kind":"one","args":[]})
        } else {
            json!({"kind":if op=="concat"{"sum"}else{"same"},"args":slots})
        };
        let mut node = json!({"id":id,"op":op,"args":refs.iter().map(|r|r.id.clone()).collect::<Vec<_>>(),"arg_types":refs.iter().map(|r|desc(&r.ty,self.p)).collect::<LangResult<Vec<_>>>()?,"result":desc(ty,self.p)?,"capacity":capacity,"shader":Value::Null,"workgroup_size":256,"ordered":false,"parallel":true});
        node["schedule"] = schedule.descriptor();
        if op == "sort" && kind == Some(Kind::U64) {
            let (merge, descriptor) = parallel::merge_sort_u64(&format!("{tag}-native"), slots[0]);
            for pass in merge.passes {
                self.shaders.insert(pass.name, pass.code);
            }
            node["merge_schedule"] = descriptor;
        }
        self.nodes.push(node);
        Ok(Some(Ref {
            id: json!({"node":id}),
            ty: ty.clone(),
        }))
    }
    fn node(
        &mut self,
        op: &str,
        ty: &Type,
        env: &GraphEnv,
        inputs: Vec<Ref>,
        expression: Option<&Expr>,
        initial: Option<&Expr>,
        callback: Option<&Expr>,
    ) -> LangResult<Ref> {
        if self.nodes.len() >= 64 {
            return Err("literal graph stage budget exceeded".into());
        }
        if *ty != Type::U64 || op != "count" {
            lanes(leaf(ty), self.p, true)?;
        }
        let mut refs: Vec<Ref> = Vec::new();
        let mut bindings = Env::new();
        let mut decl = self.declarations.to_owned();
        let mut needed = std::collections::BTreeSet::new();
        for e in [expression, initial, callback].into_iter().flatten() {
            free_vars(e, &mut std::collections::BTreeSet::new(), &mut needed);
        }
        for (name, r) in env {
            if !needed.contains(name) && !inputs.iter().any(|x| x.id == r.id) {
                continue;
            }
            let i = if let Some(i) = refs.iter().position(|v| v.id == r.id) {
                i
            } else {
                refs.push(r.clone());
                refs.len() - 1
            };
            bindings.insert(
                name.clone(),
                (
                    if matches!(r.ty, Type::List(_)) {
                        i.to_string()
                    } else {
                        load(&r.ty, &format!("a{i}"), "0u", self.p)?
                    },
                    r.ty.clone(),
                ),
            );
        }
        let slots: Vec<usize> = inputs
            .iter()
            .map(|r| refs.iter().position(|v| v.id == r.id).unwrap())
            .collect();
        let nb = refs.len();
        for i in 0..nb {
            decl.push_str(&format!(
                "@group(0) @binding({i}) var<storage,read> a{i}:array<u32>;\n"
            ));
        }
        decl.push_str(&format!(
            "@group(0) @binding({nb}) var<storage,read_write> output:array<u32>;\n"
        ));
        let mut em = Emitter {
            p: self.p,
            lines: String::new(),
            next: 0,
            budget: 100000,
        float_work: 0,
            depth: 0,
            views: vec![],
            local_lists: BTreeMap::new(),
            private: Default::default(),
            buffers: BTreeMap::new(),
        };
        let et = leaf(ty);
        let scalar = !matches!(ty, Type::List(_));
        if let Some(r) = self.parallel(op, ty, et, &refs, &slots, &mut em, &mut decl, &bindings, callback)? {
            return Ok(r);
        }
        let serial = [
            "filter", "scan", "concat", "sum", "count", "foldr", "foldl", "scalar",
        ]
        .contains(&op);
        let src = slots.first().map(|i| format!("a{i}"));
        let len = src.as_ref().map(|b| format!("{b}[0]"));
        let mut local = bindings.clone();
        let mut prefix = String::new();
        let mut literal_length = None;
        let mut literal_bounds = Vec::new();
        let mut literal_floor = 0;
        if op == "take" || op == "drop" {
            let count = em.scalar(initial.ok_or("slice count missing")?, &local, &Type::U32)?;
            em.line(format!("let clipped=min({}, {count});", len.as_ref().unwrap()));
            prefix = std::mem::take(&mut em.lines);
        }
        match op {
            "literal" => {
                let expression = expression.ok_or("literal expression missing")?;
                let bounds=em.capacity_bounds(expression,&local)?;
                literal_bounds=bounds.slots;literal_floor=bounds.fixed;
                literal_bounds.sort_unstable();
                literal_bounds.dedup();
                em.lines.clear();
                em.views.clear();
                em.local_lists.clear();
                em.private = Default::default();
                em.buffers.clear();
                literal_length = Some(em.length(expression, &local)?);
                prefix = std::mem::take(&mut em.lines);
                let value = em.element_as(expression, "i", &local, Some(et))?;
                let value = em.bind(et, &value)?;
                em.line(store(et, &value, &format!("1u+i*{}u", lanes(et, self.p, true)?), &mut 0, self.p)?);
            }
            "list" => {
                let Expr::Call(_, items) = expression.ok_or("list expression missing")? else {
                    return Err("list constructor missing".into());
                };
                em.line("switch(i){");
                for (index, item) in items.iter().enumerate() {
                    em.line(format!("case {index}u:{{"));
                    let value = em.scalar(item, &local, et)?;
                    let value = em.bind(et, &value)?;
                    em.line(store(et, &value, &format!("1u+i*{}u", lanes(et, self.p, true)?), &mut 0, self.p)?);
                    em.line("}");
                }
                em.line("default:{} }");
            }
            "take" | "drop" => {
                let index = if op == "take" { "i" } else { "(i+clipped)" };
                let value = load_list(et, src.as_ref().unwrap(), index, self.p)?;
                em.line(store(et, &value, &format!("1u+i*{}u", lanes(et,self.p,true)?), &mut 0, self.p)?);
            }
            "map" | "filter" | "map_indexed" | "zip" => {
                let Expr::Lambda(a, b) = callback.ok_or("stage callback missing")? else {
                    return Err("stage needs lambda".into());
                };
                let src_ref = &inputs[0];
                let value = load_list(leaf(&src_ref.ty), src.as_ref().unwrap(), "i", self.p)?;
                let body = if op == "map_indexed" {
                    let Expr::Lambda(x, body) = b.as_ref() else {
                        return Err("indexed nested lambda missing".into());
                    };
                    local.insert(a.clone(), ("i".into(), Type::U32));
                    local.insert(x.clone(), (value, leaf(&src_ref.ty).clone()));
                    body.as_ref()
                } else if op == "zip" {
                    let Expr::Lambda(x, body) = b.as_ref() else {
                        return Err("zip nested lambda missing".into());
                    };
                    local.insert(a.clone(), (value, leaf(&src_ref.ty).clone()));
                    local.insert(
                        x.clone(),
                        (
                            load_list(leaf(&inputs[1].ty), &format!("a{}", slots[1]), "i", self.p)?,
                            leaf(&inputs[1].ty).clone(),
                        ),
                    );
                    body.as_ref()
                } else {
                    local.insert(a.clone(), (value, leaf(&src_ref.ty).clone()));
                    b.as_ref()
                };
                let v = em.scalar(body, &local, if op == "filter" { &Type::Bool } else { et })?;
                if op == "filter" {
                    em.line(format!("if ({v}) {{"));
                    let v = load_list(et, src.as_ref().unwrap(), "i", self.p)?;
                    em.line(store(
                        et,
                        &v,
                        &format!("1u+used*{}u", lanes(et, self.p, true)?),
                        &mut 0,
                        self.p,
                    )?);
                    em.line("used++;\n}");
                } else {
                    let v = em.bind(et, &v)?;
                    em.line(store(
                        et,
                        &v,
                        &format!("1u+i*{}u", lanes(et, self.p, true)?),
                        &mut 0,
                        self.p,
                    )?);
                }
            }
            "sort" => {
                if !matches!(et, Type::U32 | Type::U64 | Type::I32) {
                    return Err("literal graph sort currently supports u32/i32".into());
                }
                let v = load_list(et, src.as_ref().unwrap(), "i", self.p)?;
                let other = load_list(et, src.as_ref().unwrap(), "j", self.p)?;
                let less = em.add("<", "other", "item", et);
                let equal = em.add("==", "other", "item", et);
                em.line(format!("let item={v};var rank=0u;for(var j=0u;j<{};j++){{let other={other};if({less}||({equal}&&j<i)){{rank++;}}}}",len.as_ref().unwrap()));
                em.line(store(
                    et,
                    "item",
                    &format!("1u+rank*{}u", lanes(et, self.p, true)?),
                    &mut 0,
                    self.p,
                )?);
            }
            "scan" => {
                let v = load_list(et, src.as_ref().unwrap(), "i", self.p)?;
                em.line(format!("acc={};", em.add("+", "acc", &v, et)));
                em.line(store(
                    et,
                    "acc",
                    &format!("1u+i*{}u", lanes(et, self.p, true)?),
                    &mut 0,
                    self.p,
                )?);
            }
            "concat" => {
                let v = load_list(et, src.as_ref().unwrap(), "i", self.p)?;
                em.line(store(
                    et,
                    &v,
                    &format!("1u+i*{}u", lanes(et, self.p, true)?),
                    &mut 0,
                    self.p,
                )?);
            }
            "sum" => {
                let v = load_list(et, src.as_ref().unwrap(), "i", self.p)?;
                em.line(format!("acc={};", em.add("+", "acc", &v, et)));
            }
            "count" => {}
            "foldr" | "foldl" => {
                let Expr::Lambda(x, b) = callback.ok_or("fold callback missing")? else {
                    return Err("fold lambda missing".into());
                };
                let Expr::Lambda(a, body) = b.as_ref() else {
                    return Err("fold nested lambda missing".into());
                };
                local.insert(
                    x.clone(),
                    (
                        load_list(leaf(&inputs[0].ty), src.as_ref().unwrap(), "i", self.p)?,
                        leaf(&inputs[0].ty).clone(),
                    ),
                );
                local.insert(a.clone(), ("acc".into(), ty.clone()));
                let v = em.scalar(body, &local, ty)?;
                em.line(format!("acc={v};"));
            }
            "scalar" => {
                let v = em.scalar(expression.ok_or("scalar expression missing")?, &local, ty)?;
                // Large exact binary32 helpers can overwhelm a device compiler
                // after inlining. Retry the existing ordered graph walk at
                // eager call/let boundaries; never pull work out of lazy arms.
                if self.float_work_limit.is_some_and(|limit| em.float_work > limit) {
                    return Err(format!("grouped scalar software-float work exceeds {} operations; ordered staging required", self.float_work_limit.unwrap()));
                }
                let v = em.bind(ty, &v)?;
                em.line(store(ty, &v, "0u", &mut 0, self.p)?);
            }
            _ => return Err("unknown literal graph stage".into()),
        }
        let body = if !serial {
            let size = if op == "list" {
                let Expr::Call(_, items) = expression.unwrap() else { unreachable!() };
                format!("{}u", items.len())
            } else if op == "literal" {
                literal_length.ok_or("literal list length missing")?
            } else if op == "take" || op == "drop" {
                if op == "take" { "clipped".into() } else { format!("({}-clipped)",len.as_ref().unwrap()) }
            } else if op == "zip" {
                format!("min({},a{}[0])", len.as_ref().unwrap(), slots[1])
            } else {
                len.clone().unwrap()
            };
            format!(
                "{prefix}let size={size};let i=gid.x;if(i==0u){{output[0]=size;}}if(i<size){{\n{}\n}}",
                em.lines
            )
        } else {
            match op {
            "filter"=>format!("if(gid.x!=0u){{return;}}var used=0u;for(var i=0u;i<{};i++){{\n{}\n}}output[0]=used;",len.unwrap(),em.lines),
            "concat"=>{let second=load_list(et,&format!("a{}",slots[1]),"i",self.p)?;format!("if(gid.x!=0u){{return;}}let n={};output[0]=n+a{}[0];for(var i=0u;i<n;i++){{{}}}for(var i=0u;i<a{}[0];i++){{{}}}",len.unwrap(),slots[1],em.lines,slots[1],store(et,&second,&format!("1u+(n+i)*{}u",lanes(et,self.p,true)?),&mut 0,self.p)?)},
            "sum"|"scan"=>format!("if(gid.x!=0u){{return;}}var acc:{}={};{}for(var i=0u;i<{};i++){{\n{}\n}}{}",wg(et)?,if *et==Type::F32{"0u"}else if *et==Type::U64{"InkU64(0u,0u)"}else if *et==Type::I32{"0i"}else{"0u"},if op=="scan"{format!("output[0]={};",len.as_ref().unwrap())}else{String::new()},len.unwrap(),em.lines,if op=="sum"{store(ty,"acc","0u",&mut 0,self.p)?}else{String::new()}),
            "foldl"=>{let mut start=Emitter{p:self.p,lines:String::new(),next:10000,budget:100000,float_work:0,depth:0,views:vec![],local_lists:BTreeMap::new(),private:Default::default(),buffers:BTreeMap::new()};let init=start.scalar(initial.ok_or("fold initial missing")?,&bindings,ty)?;format!("if(gid.x!=0u){{return;}}{}var acc:{}={init};for(var i=0u;i<{};i++){{\n{}\n}}{}",start.lines,wg(ty)?,len.unwrap(),em.lines,store(ty,"acc","0u",&mut 0,self.p)?)},
            "foldr"=>{let mut start=Emitter{p:self.p,lines:String::new(),next:10000,budget:100000,float_work:0,depth:0,views:vec![],local_lists:BTreeMap::new(),private:Default::default(),buffers:BTreeMap::new()};let init=start.scalar(initial.ok_or("fold initial missing")?,&bindings,ty)?;format!("if(gid.x!=0u){{return;}}{}var acc:{}={init};var cursor={};loop{{if(cursor==0u){{break;}}cursor--;let i=cursor;\n{}\n}}{}",start.lines,wg(ty)?,len.unwrap(),em.lines,store(ty,"acc","0u",&mut 0,self.p)?)},
            "count"=>format!("if(gid.x!=0u){{return;}}output[0]={};output[1]=0u;",len.unwrap()),
            _=>format!("if(gid.x!=0u){{return;}}{}",em.lines)
        }
        };
        decl.push_str(&format!("@compute @workgroup_size({}) fn main(@builtin(global_invocation_id) gid:vec3<u32>){{\n{body}\n}}",if serial{1}else{64}));
        let id = self.nodes.len();
        let shader = format!("graph-{}-{id}.wgsl", self.index);
        self.shaders.insert(shader.clone(), decl);
        let capacity = if op == "list" {
            let Expr::Call(_, items) = expression.unwrap() else { unreachable!() };
            json!({"kind":"fixed","value":items.len(),"args":[]})
        } else if op == "literal" {
            if literal_bounds.is_empty() {json!({"kind":"fixed","value":literal_floor,"args":[]})}
            else if literal_floor==0 {json!({"kind":"max","args":literal_bounds})}
            else {json!({"kind":"max","floor":literal_floor,"args":literal_bounds})}
        } else if scalar {
            json!({"kind":"one","args":[]})
        } else {
            json!({"kind":if op=="zip"{"min"}else if op=="concat"{"sum"}else{"same"},"args":slots})
        };
        self.nodes.push(json!({"id":id,"op":op,"args":refs.iter().map(|r|r.id.clone()).collect::<Vec<_>>(),"arg_types":refs.iter().map(|r|desc(&r.ty,self.p)).collect::<LangResult<Vec<_>>>()?,"result":desc(ty,self.p)?,"capacity":capacity,"shader":shader,"workgroup_size":if serial{1}else{64},"ordered":serial}));
        Ok(Ref {
            id: json!({"node":id}),
            ty: ty.clone(),
        })
    }
}
pub(super) fn lower(
    f: &Function,
    p: &Program,
    index: usize,
    declarations: &str,
    limits: ComputeLimits,
) -> LangResult<(Value, BTreeMap<String, String>)> {
    let mut env = GraphEnv::new();
    for (i, (n, t)) in f.params.iter().enumerate() {
        if *t != Type::U64 {
            lanes(leaf(t), p, true)?;
        }
        env.insert(
            n.clone(),
            Ref {
                id: json!({"param":i}),
                ty: t.clone(),
            },
        );
    }
    let mut g = Graph {
        p,
        declarations,
        index,
        nodes: Vec::new(),
        shaders: BTreeMap::new(),
        remaining: 10000,
        depth: 0,
        alias: 0,
        float_work_limit: limits.max_grouped_scalar_float_ops,
    };
    let out = match g.walk(&f.body, &env, Some(&f.result)) {
        Ok(out) => out,
        Err(reason) if heavy(&f.body,p,&check::params_env(&f.params)?,&f.result)==0 => {
            // Internal owners need not become graph/host intermediates. When a
            // staged decomposition is unavailable, run the complete body through
            // the same bounded literal emitter and explicit output capacity. Keep lazy control inside
            // that shader and preserve direct filter/scan/sort work restrictions.
            g.nodes.clear();g.shaders.clear();
            g.node(if scalar_result(&f.result){"scalar"}else{"literal"},&f.result,&env,vec![],Some(&f.body),None,None)
                .map_err(|fallback|format!("{reason}; literal body: {fallback}"))?
        }
        Err(reason) => return Err(reason),
    };
    // Full u64 arithmetic uses exact two-lane helpers in literal stages.
    Ok((
        json!({"schema":1,"nodes":g.nodes,"output":out.id,"result":desc(&f.result,p)?,"semantics":"eager array stages; integer scans/sums (exactly wrapping), stable filters, integer radix sorts and concatenation run as parallel multi-pass schedules; float scans/sums, foldr, foldl and fold_until keep their ordered serial stage; no float reassociation or fusion","limitations":["bounded 64 stages and 24 traversal depth","parallel schedules support capacities up to 256^3 elements","ordered float reductions and folds run serially","exact integer-lane binary32; canonical arithmetic NaN","feedback requires matching bounded capacities and all stages to have graph descriptors"]}),
        g.shaders,
    ))
}
