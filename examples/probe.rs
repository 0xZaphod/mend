//! Dev probe: prints model I/O and times one inference on CPU or WebGPU.
//! cargo run --release --example probe -- [gpu]
use ort::{ep, session::Session, value::Tensor};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let env = ort::init().with_name("probe").build()?;
    let dir = dirs::data_dir().unwrap().join("mend/models");
    let gpu = std::env::args().any(|a| a == "gpu");
    for f in ["migan_pipeline_v2.onnx", "lama_fp32.onnx"] {
        let mut b = Session::builder(&env)?;
        if gpu {
            b = b.with_execution_providers([ep::WebGPU::default().build().error_on_failure()]).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        let t = Instant::now();
        let mut s = b.commit_from_file(dir.join(f))?;
        println!("== {f} (load {:?})", t.elapsed());
        for i in s.inputs() {
            println!("  in  {} {:?}", i.name(), i.dtype());
        }
        for o in s.outputs() {
            println!("  out {} {:?}", o.name(), o.dtype());
        }
        let n = 512usize;
        for run in 0..3 {
            let t = Instant::now();
            let out = if f.starts_with("migan") {
                let img = Tensor::from_array(([1usize, 3, n, n], vec![128u8; 3 * n * n]))?;
                let mask = Tensor::from_array(([1usize, 1, n, n], vec![255u8; n * n]))?;
                s.run(ort::inputs![img, mask])?
            } else {
                let img = Tensor::from_array(([1usize, 3, n, n], vec![0.5f32; 3 * n * n]))?;
                let mask = Tensor::from_array(([1usize, 1, n, n], vec![0f32; n * n]))?;
                s.run(ort::inputs![img, mask])?
            };
            let o = &out[0];
            println!("  run{run} {:?} -> {:?}", t.elapsed(), o.dtype());
            if let Ok((_, d)) = o.try_extract_tensor::<f32>() {
                println!("    f32 sample {:?}", &d[..4]);
            } else if let Ok((_, d)) = o.try_extract_tensor::<u8>() {
                println!("    u8 sample {:?}", &d[..4]);
            }
        }
    }
    Ok(())
}
