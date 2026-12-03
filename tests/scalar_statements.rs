use ink_lowering_gpu::{compute, core::CheckedModule, eval, syntax::parse};
use serde_json::{json, Value};

fn emission(source: &str) -> ink_lowering_gpu::gpu::Emission {
    compute::lower_with_limits(&CheckedModule::from_source(parse(source).unwrap()).unwrap(), compute::ComputeLimits{max_grouped_scalar_float_ops:Some(64)}).unwrap()
}

fn function<'a>(e: &'a ink_lowering_gpu::gpu::Emission, name: &str) -> &'a Value {
    e.manifest["functions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["name"] == name)
        .unwrap()
}

#[test]
fn balanced_scalar_calls_keep_bounded_ordered_stages_and_valid_exact_word_shaders() {
    let mut source = String::from("module ScalarStatements;record Coeff{scale:f32,bias:f32,}fn leaf(w:Coeff,x:f32)->f32{let a=x*w.scale;let b=a+w.bias;return choose(b<0.0,-b,b);}fn word(x:u64)->u64{return (x*18446744073709551615)+7;}fn signed(x:i32)->i32{return (x*2147483647)+1;}fn scoped(x:u32)->u32{let y=quot_or(x,0,7);return choose(x==0,y,x+y);} ");
    let mut previous = "leaf".to_string();
    for index in 0..8 {
        let name = format!("level_{index}");
        source.push_str(&format!(
            "fn {name}(w:Coeff,x:f32)->f32{{return {previous}(w,{previous}(w,x));}}"
        ));
        previous = name;
    }
    let e = emission(&source);
    let checked=CheckedModule::from_source(parse(&source).unwrap()).unwrap();
    let original=compute::lower(&checked).unwrap();
    assert_eq!(function(&original,&previous)["graph"]["nodes"].as_array().unwrap().len(),1,"default fused emission must remain available without a capacity override");
    assert_eq!(original.manifest["core_sha256"],e.manifest["core_sha256"]);
    let root = function(&e, &previous);
    assert!(root["graph"].is_object(), "{}", root["fallback_reason"]);
    let nodes = root["graph"]["nodes"].as_array().unwrap();
    assert!(nodes.len() > 1 && nodes.len() <= 64);
    assert!(nodes.iter().all(|node| node["op"] == "scalar" && node["capacity"]["kind"] == "one"));
    for (name, code) in &e.shaders {
        let module = naga::front::wgsl::parse_str(code)
            .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(code)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
    let p = parse(&source).unwrap();
    for (name, args, expected) in [
        ("word", vec![eval::Value::U64(u64::MAX)], json!(8)),
        (
            "signed",
            vec![eval::Value::I32(i32::MIN)],
            json!(-2147483647),
        ),
        ("scoped", vec![eval::Value::U32(0)], json!(7)),
        ("scoped", vec![eval::Value::U32(u32::MAX)], json!(6)),
    ] {
        assert_eq!(
            eval::call(&p, name, args, &mut 100000).unwrap().json(),
            expected
        );
        assert_eq!(
            function(&e, name)["graph"]["nodes"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }
}

#[test]
fn wide_integer_groups_stay_single_stage_and_large_lazy_float_arms_do_not_escape() {
    let mut source=String::from("module Capacity;fn word(x:u64)->u64{return x*18446744073709551615+7;}fn float(x:f32)->f32{return x*1.0009765625+0.125;}");
    let(mut word,mut float)=("word".to_string(),"float".to_string());
    for i in 0..8{
        let(w,f)=(format!("w{i}"),format!("f{i}"));
        source.push_str(&format!("fn {w}(x:u64)->u64{{return {word}({word}(x));}}fn {f}(x:f32)->f32{{return {float}({float}(x));}}"));
        word=w;float=f;
    }
    source.push_str(&format!("fn guarded(c:Bool,x:f32)->f32{{return choose(c,{float}(x),x);}}fn discarded(x:f32)->f32{{let unused={float}(x);return x;}}"));
    let bundle=emission(&source);
    assert_eq!(function(&bundle,&word)["graph"]["nodes"].as_array().unwrap().len(),1,"integer groups retain their existing literal shader");
    let original=compute::lower(&CheckedModule::from_source(parse(&source).unwrap()).unwrap()).unwrap();
    let shader=function(&bundle,&word)["graph"]["nodes"][0]["shader"].as_str().unwrap();
    let baseline=function(&original,&word)["graph"]["nodes"][0]["shader"].as_str().unwrap();
    assert_eq!(bundle.shaders[shader],original.shaders[baseline],"unaffected integer shader bytes must remain exact");
    let float_nodes=function(&bundle,&float)["graph"]["nodes"].as_array().unwrap();
    assert!(float_nodes.len()>1);
    let guarded=function(&bundle,"guarded");
    assert!(guarded["graph"].is_null(),"a lazy arm must never become an eager graph dependency");
    assert!(guarded["fallback_reason"].as_str().unwrap().contains("software-float"));
    let unused=function(&bundle,"discarded")["graph"]["nodes"].as_array().unwrap();
    assert_eq!(unused.len(),float_nodes.len(),"unused eager source work remains in the graph before its returned input");
    assert_eq!(function(&bundle,"discarded")["graph"]["output"],json!({"param":0}));
}

#[test]
fn transitive_collections_keep_eager_stages_and_lazy_scalar_control() {
    let e = emission("module CollectionBoundaries;fn inner(xs:List<u32>)->u32{return sum(xs.map(fn(x)=>x+1));}fn middle(xs:List<u32>)->u32{return inner(xs);}fn outer(xs:List<u32>)->u32{return middle(xs)+7;}fn guarded(xs:List<u32>,c:Bool)->u32{return choose(c,inner(xs),9);}");
    let outer = function(&e, "outer");
    let ops: Vec<_> = outer["graph"]["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n["op"].as_str().unwrap())
        .collect();
    assert_eq!(ops, ["map", "sum", "scalar"]);
    let guarded=function(&e,"guarded");
    assert!(guarded["fallback_reason"].is_null());
    let nodes=guarded["graph"]["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(),1);assert_eq!(nodes[0]["op"],"scalar");
    let code=&e.shaders[nodes[0]["shader"].as_str().unwrap()];
    let module=naga::front::wgsl::parse_str(code).unwrap();
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::empty()).validate(&module).unwrap();
}

#[test]
fn sequential_scalar_bindings_keep_a_gpu_map_eligible() {
    use std::fmt::Write;

    let mut source = String::from("module SequentialBindings; fn initial(x:f32)->f32{return x;}");
    let mut previous = "initial".to_string();
    // Each helper is shallow enough for the executable core. Inlining them
    // must preserve the depth of their sequential statements.
    for layer in 0..3 {
        let name = format!("adjust{layer}");
        write!(source, "fn {name}(x:f32)->f32{{let y0=x;").unwrap();
        for index in 1..=20 {
            write!(source, "let y{index}=y{}+1.0;", index - 1).unwrap();
        }
        write!(source, "return {previous}(y20);}}").unwrap();
        previous = name;
    }
    write!(source, "fn mapped(xs:List<f32>)->List<f32>{{return xs.map(fn(x)=>{previous}(x));}}").unwrap();
    let bundle = emission(&source);
    let mapped = function(&bundle, "mapped");
    assert!(mapped["fallback_reason"].is_null(), "{}", mapped["fallback_reason"]);
    assert!(mapped["graph"].is_object() || mapped["shader"].is_string());
    for shader in bundle.shaders.values() {
        let module = naga::front::wgsl::parse_str(shader).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        ).validate(&module).unwrap();
    }
}

#[test]
fn generic_gpu_entrypoint_preserves_default_and_rejects_zero_capacity() {
    let module=CheckedModule::from_source(parse("module Limits;fn scaled(x:f32)->f32{return (x*1.25)+0.5;}").unwrap()).unwrap();
    let default=ink_lowering_gpu::gpu::lower(&module).unwrap();
    let explicit=ink_lowering_gpu::gpu::lower_with_limits(&module,compute::ComputeLimits::default()).unwrap();
    assert_eq!(default.manifest,explicit.manifest);assert_eq!(default.shaders,explicit.shaders);
    let zero=compute::ComputeLimits{max_grouped_scalar_float_ops:Some(0)};
    assert!(zero.validate().is_err());
    assert!(compute::lower_with_limits(&module,zero).err().unwrap().contains("positive"));
    assert!(compute::lower_entry_with_limits(&module,"scaled",zero).is_err());
    assert!(ink_lowering_gpu::gpu::lower_with_limits(&module,zero).is_err());
    let integer=CheckedModule::from_source(parse("module Integer;fn total(xs:List<u32>)->u32{return sum(xs);}").unwrap()).unwrap();
    let before=ink_lowering_gpu::gpu::lower(&integer).unwrap();
    let after=ink_lowering_gpu::gpu::lower_with_limits(&integer,compute::ComputeLimits{max_grouped_scalar_float_ops:Some(1)}).unwrap();
    assert_eq!(before.manifest,after.manifest);assert_eq!(before.shaders,after.shaders);
    assert!(ink_lowering_gpu::gpu::lower_with_limits(&integer,zero).is_err());
}
