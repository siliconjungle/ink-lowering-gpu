//! Literal WebGPU lowering. Eligibility is a backend capability check, not an
//! optimisation theorem. Every source collection stage remains a separate stage.
use crate::{check, core, syntax::*, LangResult};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

fn kind(t: &Type) -> LangResult<String> {
    Ok(match t {
        Type::U32 => "u32".into(),
        Type::U64 => "u64".into(),
        Type::Bool => "bool".into(),
        Type::List(t) if check::is_word(t) => format!("list_{}", kind(t)?),
        _ => {
            return Err(
                "GPU bundle CPU ABI supports word/Bool results and word-list/scalar parameters"
                    .into(),
            )
        }
    })
}
struct Scalar<'a> {
    p: &'a Program,
    next: usize,
    lines: String,
    remaining: usize,
}
impl Scalar<'_> {
    fn emit(
        &mut self,
        e: &Expr,
        env: &BTreeMap<String, (String, Type)>,
        want: &Type,
    ) -> LangResult<String> {
        if self.remaining == 0 {
            return Err("shader expression budget exceeded".into());
        }
        self.remaining -= 1;
        let types = env
            .iter()
            .map(|(n, (_, t))| (n.clone(), t.clone()))
            .collect();
        let ty = check::infer_as(e, &types, self.p, want)?;
        if !matches!(ty, Type::U32 | Type::Bool) {
            return Err("GPU scalar expressions require u32/Bool".into());
        }
        match e {
            Expr::Num(n) if ty == Type::U32 => Ok(format!("{n}u")),
            Expr::Bool(b) => Ok(b.to_string()),
            Expr::Var(n) => env
                .get(n)
                .map(|(x, _)| x.clone())
                .ok_or_else(|| format!("GPU unknown binding {n}")),
            Expr::Call(n,a) if ink_core::word::primitive(n) => {
                let mut values=Vec::new();
                for (arg,ty) in a.iter().zip(ink_core::word::arguments(n,&ty)) {
                    let value=self.emit(arg,env,&ty)?;
                    let name=format!("ink_word_{}",self.next);self.next+=1;
                    self.lines.push_str(&format!("let {name}:u32={value};\n"));
                    values.push(name);
                }
                crate::word_emit::expression(n,&values,&ty)
            }
            Expr::Binary(op, a, b) => {
                let operand = if check::is_word(&ty) {
                    ty
                } else {
                    check::hint(a, &types, self.p)
                        .or_else(|| check::hint(b, &types, self.p))
                        .unwrap_or(Type::Bool)
                };
                let x = self.emit(a, env, &operand)?;
                // Statements in choose/calls must retain source branch laziness.
                if op == "&&" || op == "||" {
                    let tmp = format!("ink_tmp_{}", self.next);
                    self.next += 1;
                    self.lines.push_str(&format!(
                        "var {tmp}:bool={x};\nif ({}{}) {{\n",
                        if op == "||" { "!" } else { "" },
                        tmp
                    ));
                    let y = self.emit(b, env, &operand)?;
                    self.lines.push_str(&format!("{tmp}={y};\n}}\n"));
                    Ok(tmp)
                } else {
                    let y = self.emit(b, env, &operand)?;
                    Ok(format!("({x} {op} {y})"))
                }
            }
            Expr::Call(n, args) if n == "choose" => {
                let c = self.emit(&args[0], env, &Type::Bool)?;
                let tmp = format!("ink_tmp_{}", self.next);
                self.next += 1;
                let t = if ty == Type::Bool { "bool" } else { "u32" };
                self.lines
                    .push_str(&format!("var {tmp}:{t};\nif ({c}) {{\n"));
                let a = self.emit(&args[1], env, &ty)?;
                self.lines.push_str(&format!("{tmp}={a};\n}} else {{\n"));
                let b = self.emit(&args[2], env, &ty)?;
                self.lines.push_str(&format!("{tmp}={b};\n}}\n"));
                Ok(tmp)
            }
            Expr::Call(n, args) => {
                let f = self
                    .p
                    .functions
                    .iter()
                    .find(|f| &f.name == n)
                    .ok_or("GPU aggregate/nested collection is outside scalar shader subset")?
                    .clone();
                let mut local = BTreeMap::new();
                for (arg, (name, t)) in args.iter().zip(&f.params) {
                    let v = self.emit(arg, env, t)?;
                    let tmp = format!("ink_tmp_{}", self.next);
                    self.next += 1;
                    self.lines.push_str(&format!(
                        "let {tmp}:{}={v};\n",
                        if *t == Type::Bool { "bool" } else { "u32" }
                    ));
                    local.insert(name.clone(), (tmp, t.clone()));
                }
                self.emit(&f.body, &local, &f.result)
            }
            _ => {
                Err("GPU scalar subset excludes nested lists, folds and non-u32 arithmetic".into())
            }
        }
    }
}
const STAGE_BINDINGS:&str="@group(0) @binding(0) var<storage,read> input_data:array<u32>;\n@group(0) @binding(1) var<storage,read_write> output_data:array<u32>;\n@group(0) @binding(2) var<storage,read> input_length:u32;\n@group(0) @binding(3) var<storage,read_write> output_length:u32;\n@group(0) @binding(4) var<storage,read> params:array<u32>;\n";
fn stages(
    p: &Program,
    f: &Function,
    e: &Expr,
    env: &BTreeMap<String, (String, Type)>,
    out: &mut Vec<(String, String)>,
    want: Option<&Type>,
) -> LangResult<usize> {
    // Context reaches a filter receiver, but never a map receiver. Validate
    // the original checked intermediate width before emitting a u32 stage.
    let types = check::params_env(&f.params)?;
    if check::infer_context(e, &types, p, want)? != Type::List(Box::new(Type::U32)) {
        return Err("GPU pipeline requires u32 at every intermediate stage".into());
    }
    match e {
        Expr::Var(n) => {
            let i = f
                .params
                .iter()
                .position(|(name, _)| name == n)
                .ok_or("GPU list root must be a parameter")?;
            if f.params[i].1 != Type::List(Box::new(Type::U32)) {
                return Err("GPU list elements must be u32".into());
            }
            Ok(i)
        }
        Expr::Method(xs, method, args) if method == "map" || method == "filter" => {
            let root = stages(
                p,
                f,
                xs,
                env,
                out,
                if method == "filter" { want } else { None },
            )?;
            let Expr::Lambda(var, body) = &args[0] else {
                return Err("GPU stage lambda missing".into());
            };
            let mut local = env.clone();
            local.insert(var.clone(), ("input_data[gid.x]".into(), Type::U32));
            let mut scalar = Scalar {
                p,
                next: 0,
                lines: String::new(),
                remaining: 10_000,
            };
            let value = scalar.emit(
                body,
                &local,
                if method == "filter" {
                    &Type::Bool
                } else {
                    &Type::U32
                },
            )?;
            let shader = if method == "map" {
                format!("{STAGE_BINDINGS}\n@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid:vec3<u32>) {{\nif(gid.x==0u){{output_length=input_length;}}\nif(gid.x<input_length){{\n{}output_data[gid.x]={value};\n}}\n}}",scalar.lines)
            } else {
                format!("{STAGE_BINDINGS}\n@group(0) @binding(5) var<storage,read_write> prefixes:array<u32>;\n@group(0) @binding(6) var<storage,read_write> counts:array<u32>;\nvar<workgroup> scan:array<u32,256>;\n@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {{\nvar selected=0u;\nif(gid.x<input_length){{\n{}if({value}){{selected=1u;}}\n}}\nscan[lid.x]=selected;\nworkgroupBarrier();\nfor(var stride=1u;stride<256u;stride*=2u){{\nvar previous=0u;if(lid.x>=stride){{previous=scan[lid.x-stride];}}\nworkgroupBarrier();scan[lid.x]+=previous;workgroupBarrier();\n}}\nif(gid.x<input_length){{prefixes[gid.x]=scan[lid.x];}}\nif(lid.x==255u){{counts[group.x]=scan[255];}}\n}}",scalar.lines)
            };
            out.push((method.clone(), shader));
            Ok(root)
        }
        _ => Err(
            "GPU requires a literal map/filter pipeline rooted in one List<u32> parameter".into(),
        ),
    }
}
fn candidate(p: &Program, f: &Function) -> LangResult<(Value, Vec<(String, String)>)> {
    if f.params
        .iter()
        .filter(|(_, t)| matches!(t, Type::List(_)))
        .count()
        != 1
        || f.params.iter().any(|(_, t)| {
            !matches!(t, Type::U32 | Type::Bool) && *t != Type::List(Box::new(Type::U32))
        })
    {
        return Err("GPU candidate requires one List<u32> and u32/Bool scalar parameters".into());
    }
    let Expr::Call(aggregate, args) = &f.body else {
        return Err("GPU candidate must return sum or count".into());
    };
    if !["sum", "count"].contains(&aggregate.as_str()) {
        return Err(
            "GPU currently supports sum/count results; order-sensitive folds stay on CPU".into(),
        );
    }
    if aggregate == "sum" && f.result != Type::U32 || aggregate == "count" && f.result != Type::U64
    {
        return Err("GPU aggregate result type mismatch".into());
    }
    let env = f
        .params
        .iter()
        .enumerate()
        .filter(|(_, (_, t))| !matches!(t, Type::List(_)))
        .map(|(i, (n, t))| {
            (
                n.clone(),
                (
                    if *t == Type::Bool {
                        format!("(params[{i}] != 0u)")
                    } else {
                        format!("params[{i}]")
                    },
                    t.clone(),
                ),
            )
        })
        .collect();
    let mut output = Vec::new();
    let list_want = Type::List(Box::new(Type::U32));
    let list_param = stages(
        p,
        f,
        &args[0],
        &env,
        &mut output,
        if aggregate == "sum" {
            Some(&list_want)
        } else {
            None
        },
    )?;
    Ok((
        json!({"list_param":list_param,"aggregate":aggregate}),
        output,
    ))
}
/// A target artifact contains no scheduling or CPU fallback policy.
pub struct Emission {
    pub manifest: Value,
    pub shaders: BTreeMap<String, String>,
}
pub fn lower(checked: &core::CheckedModule) -> LangResult<Emission> {
    lower_with_limits(checked, crate::compute::ComputeLimits::default())
}
/// Literal target compiler capacity; no automatic placement or rewrite policy.
pub fn lower_with_limits(checked: &core::CheckedModule, limits: crate::compute::ComputeLimits) -> LangResult<Emission> {
    limits.validate()?;
    let p = checked.pure_program()?;
    if crate::compute::needed(p) {
        return crate::compute::lower_with_limits(checked, limits);
    }
    let mut files = Vec::new();
    let mut functions = Vec::new();
    for (index, f) in p.functions.iter().enumerate() {
        let params = f
            .params
            .iter()
            .map(|(n, t)| Ok(json!({"name":n,"type":kind(t)?})))
            .collect::<LangResult<Vec<_>>>()?;
        let (gpu, reason) = match candidate(p, f) {
            Ok((mut metadata, stages)) => {
                let mut descriptors = Vec::new();
                for (stage, (kind, shader)) in stages.into_iter().enumerate() {
                    let name = format!("function_{index}_stage_{stage}.wgsl");
                    descriptors.push(json!({"kind":kind,"shader":name}));
                    files.push((name, shader));
                }
                metadata["stages"] = json!(descriptors);
                (metadata, Value::Null)
            }
            Err(reason) => (Value::Null, json!(reason)),
        };
        functions.push(json!({"name":f.name,"index":index,"precondition":p.contracts.precondition_checks.get(&f.name).map(|name|json!({"name":name,"index":p.functions.iter().position(|g|&g.name==name).unwrap(),"result":"bool","params":params})),"params":params,"result":kind(&f.result)?,"gpu":gpu,"cpu_reason":reason}));
    }
    files.extend([
        (
            "sum.wgsl".into(),
            include_str!("../shaders/gpu-sum.wgsl").into(),
        ),
        (
            "count.wgsl".into(),
            include_str!("../shaders/gpu-count.wgsl").into(),
        ),
        (
            "filter-offsets.wgsl".into(),
            include_str!("../shaders/gpu-filter-offsets.wgsl").into(),
        ),
        (
            "filter-scatter.wgsl".into(),
            include_str!("../shaders/gpu-filter-scatter.wgsl").into(),
        ),
    ]);
    let manifest = json!({"schema":1,"backend":"webgpu-wgpu-v1","core_semantics":checked.semantics(),"core_sha256":checked.identity()?,"functions":functions,"shaders":files.iter().map(|(n,s)|(n.clone(),format!("{:x}",Sha256::digest(s.as_bytes())))).collect::<BTreeMap<_,_>>(),"trust":["Rust type checker","literal C and WGSL lowering","parallel u32 sum and stable filter primitives","C/LLVM and wgpu/WebGPU shader toolchains and drivers","host ABI and runtime"],"proof_claim":"no GPU backend or shader correctness proof; no new optimisation laws; literal source stages retained","selection":"shared ink-abi decision contract over saved target profiles; no runtime trials","limitations":["GPU subset: u32 map/filter followed by sum/count, one list and u32/Bool scalars","u64, exact integers, nested collections, order-sensitive folds and transactions remain on CPU","GPU unavailable, device loss, limits or validation errors fall back to compiled CPU","no universal performance or all-device GPU guarantee"]});
    Ok(Emission {
        manifest,
        shaders: files.into_iter().collect(),
    })
}
