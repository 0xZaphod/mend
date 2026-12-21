//! Dev probe: prints a model's inputs/outputs and optionally times one run with
//! synthetic inputs on CPU or WebGPU.
//!
//! cargo run --release --example probe -- MODEL.onnx [gpu] [run] [dim=VALUE ...]
//! `dim=` sets symbolic/unknown dimensions by name (e.g. num_points=1), default 1.
use ort::{
    ep,
    session::Session,
    value::{DynValue, Tensor, TensorElementType as T, ValueType},
};
use std::collections::HashMap;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("model path");
    let gpu = args.iter().any(|a| a == "gpu");
    let run = args.iter().any(|a| a == "run");
    let dims: HashMap<String, i64> =
        args.iter().filter_map(|a| a.strip_prefix("dim=")?.split_once('=').map(|(k, v)| (k.to_string(), v.parse().unwrap()))).collect();

    let env = ort::init().with_name("probe").build()?;
    let mut b = Session::builder(&env)?;
    if gpu {
        let mut w = ep::WebGPU::default();
        if let Ok(nodes) = std::env::var("FORCE_CPU")
            && !nodes.is_empty()
        {
            w = w.with_force_cpu_node_names(nodes.replace(',', "\n"));
        }
        b = b.with_execution_providers([w.build().error_on_failure()]).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    let t = Instant::now();
    let mut s = b.commit_from_file(path)?;
    println!("== {path} (load {:.2?}, {})", t.elapsed(), if gpu { "gpu" } else { "cpu" });
    let mut inputs: Vec<(String, DynValue)> = Vec::new();
    for i in s.inputs() {
        println!("  in  {} {:?}", i.name(), i.dtype());
        if let ValueType::Tensor { ty, shape, dimension_symbols } = i.dtype() {
            let shp: Vec<usize> = shape
                .iter()
                .zip(dimension_symbols.iter())
                .map(|(&d, sym)| if d > 0 { d as usize } else { *dims.get(sym.as_str()).or(dims.get(i.name())).unwrap_or(&1) as usize })
                .collect();
            let n: usize = shp.iter().product();
            let v: DynValue = match ty {
                T::Float32 => Tensor::from_array((shp, vec![0.5f32; n]))?.into_dyn(),
                T::Int64 => Tensor::from_array((shp, vec![1i64; n]))?.into_dyn(),
                T::Int32 => Tensor::from_array((shp, vec![1i32; n]))?.into_dyn(),
                T::Uint8 => Tensor::from_array((shp, vec![128u8; n]))?.into_dyn(),
                T::Bool => Tensor::from_array((shp, vec![false; n]))?.into_dyn(),
                other => anyhow::bail!("unsupported input type {other:?}"),
            };
            inputs.push((i.name().to_string(), v));
        }
    }
    for o in s.outputs() {
        println!("  out {} {:?}", o.name(), o.dtype());
    }
    if run {
        for r in 0..3 {
            let t = Instant::now();
            let feed: Vec<(String, &DynValue)> = inputs.iter().map(|(k, v)| (k.clone(), v)).collect();
            let out = s.run(feed)?;
            let shapes: Vec<String> = out.iter().map(|(k, v)| format!("{k}{:?}", v.shape())).collect();
            println!("  run{r} {:.1?} -> {}", t.elapsed(), shapes.join(" "));
        }
    }
    Ok(())
}
