//! Optional model downloader: fetches the Whisper base.en model files and the
//! StyleTTS2 LibriTTS checkpoint from Hugging Face, then converts the PyTorch
//! checkpoint to the flat safetensors format used by the inference model.
//!
//! This is the ONLY place in the runtime that touches the network, and it is
//! only invoked when the user explicitly asks for it (`fetch-models` / the
//! mixer's "Download Models" button).

use anyhow::{anyhow, bail, Context, Result};
use candle_core::pickle::{Object, Stack, TensorInfo};
use candle_core::{DType, Device, Tensor};
use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

const WHISPER_BASE_URL: &str = "https://huggingface.co/openai/whisper-base.en/resolve/main";
const WHISPER_FILES: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];

/// `yl4579/StyleTTS2-LibriTTS` checkpoint on Hugging Face.
const STYLETTS2_CKPT_URL: &str = "https://huggingface.co/yl4579/StyleTTS2-LibriTTS/resolve/main/Models/LibriTTS/epochs_2nd_00020.pth";

const KEEP_MODULES: [&str; 8] = [
    "bert",
    "text_encoder",
    "bert_encoder",
    "predictor",
    "decoder",
    "style_encoder",
    "predictor_encoder",
    "diffusion",
];

pub fn run_fetch_models(model_dir: &Path, whisper_dir: &Path, force: bool) -> Result<()> {
    std::fs::create_dir_all(model_dir)
        .with_context(|| format!("creating {}", model_dir.display()))?;
    std::fs::create_dir_all(whisper_dir)
        .with_context(|| format!("creating {}", whisper_dir.display()))?;

    println!(
        "[download] Optional model download (requires internet). Model dir: {} | Whisper dir: {}",
        model_dir.display(),
        whisper_dir.display()
    );

    // --- Whisper base.en (public Hugging Face files)
    for file in WHISPER_FILES {
        let dest = whisper_dir.join(file);
        if dest.exists() && !force {
            println!("[download] Whisper {file}: already present, skipping");
            continue;
        }
        let url = format!("{WHISPER_BASE_URL}/{file}");
        download_to_file(&url, &dest, true)?;
    }

    // --- StyleTTS2 LibriTTS checkpoint -> converted model.safetensors
    let model_safetensors = model_dir.join("model.safetensors");
    if model_safetensors.exists() && !force {
        println!(
            "[download] StyleTTS2 model.safetensors: already present at {}, skipping",
            model_safetensors.display()
        );
    } else {
        let raw_pth = model_dir.join("epochs_2nd_00020.pth");
        let part = model_dir.join("epochs_2nd_00020.pth.part");
        let need_checkpoint = force || !raw_pth.exists();
        if !need_checkpoint {
            println!("[download] Using existing checkpoint {}", raw_pth.display());
        } else {
            download_to_file(STYLETTS2_CKPT_URL, &part, true)?;
            std::fs::rename(&part, &raw_pth)
                .with_context(|| format!("renaming {} to {}", part.display(), raw_pth.display()))?;
        }

        println!(
            "[convert] Converting {} -> {} (folding weight_norm / spectral_norm)...",
            raw_pth.display(),
            model_safetensors.display()
        );
        let t0 = Instant::now();
        convert_checkpoint(&raw_pth, &model_safetensors)?;
        println!(
            "[convert] Wrote {} in {:.1}s",
            model_safetensors.display(),
            t0.elapsed().as_secs_f64()
        );
        // The raw PyTorch checkpoint is ~770 MB and no longer needed once converted.
        if let Err(err) = std::fs::remove_file(&raw_pth) {
            println!(
                "[convert] note: could not remove temporary checkpoint {}: {err}",
                raw_pth.display()
            );
        }
    }

    println!("[download] All models are ready.");
    Ok(())
}

fn download_to_file(url: &str, dest: &Path, overwrite: bool) -> Result<()> {
    if dest.exists() && !overwrite {
        println!("[download] {} already exists, skipping", dest.display());
        return Ok(());
    }
    let part = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("")
    ));
    let name = dest.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    println!("[download] GET {url}");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(120))
        .build();
    let response = agent
        .get(url)
        .call()
        .with_context(|| format!("HTTP request failed for {url}"))?;
    let total: Option<u64> = response
        .header("Content-Length")
        .and_then(|s| s.trim().parse::<u64>().ok());
    let mut reader = response.into_reader();
    let mut file =
        std::fs::File::create(&part).with_context(|| format!("creating {}", part.display()))?;
    let mut done: u64 = 0;
    let mut last_report = Instant::now() - Duration::from_secs(5);
    let mut next_report_bytes: u64 = 0;
    let mut buf = vec![0u8; 128 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("reading response body for {url}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
        if done >= next_report_bytes || last_report.elapsed() >= Duration::from_secs(2) {
            match total {
                Some(t) if t > 0 => println!(
                    "[download] {name}: {:.1}/{:.1} MB ({:.0}%)",
                    done as f64 / 1e6,
                    t as f64 / 1e6,
                    (done as f64 / t as f64 * 100.0).min(100.0)
                ),
                _ => println!("[download] {name}: {:.1} MB", done as f64 / 1e6),
            }
            next_report_bytes = done + (total.unwrap_or(0) / 20).max(4_000_000);
            last_report = Instant::now();
        }
    }
    file.flush()?;
    drop(file);
    if let Some(t) = total {
        if done != t {
            bail!("download incomplete for {name}: got {done} of {t} bytes");
        }
    }
    std::fs::rename(&part, dest)
        .with_context(|| format!("renaming {} to {}", part.display(), dest.display()))?;
    println!(
        "[download] Saved {} ({:.1} MB)",
        dest.display(),
        done as f64 / 1e6
    );
    Ok(())
}

fn convert_checkpoint(pth_path: &Path, out_path: &Path) -> Result<()> {
    let file =
        std::fs::File::open(pth_path).with_context(|| format!("opening {}", pth_path.display()))?;
    let mut zip = zip::ZipArchive::new(BufReader::new(file))
        .with_context(|| format!("reading torch zip archive {}", pth_path.display()))?;
    let pkl_name = zip
        .file_names()
        .filter_map(|n| n.ok())
        .find(|n| n.ends_with("data.pkl"))
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow!("no data.pkl found inside {}", pth_path.display()))?;
    let dir_name = pkl_name
        .strip_suffix(".pkl")
        .ok_or_else(|| anyhow!("unexpected pickle path {pkl_name}"))?
        .to_string();

    // Parse the pickle to get tensor metadata (name, shape, storage location).
    let top = {
        let reader = zip.by_name(&pkl_name)?;
        let mut br = BufReader::new(reader);
        let mut stack = Stack::empty();
        stack.read_loop(&mut br)?;
        stack.finalize()?
    };
    let tree = match top {
        Object::Dict(entries) => entries
            .into_iter()
            .find(|(k, _)| matches!(k, Object::Unicode(s) if s == "net"))
            .map(|(_, v)| v)
            .unwrap_or_else(|| Object::Dict(Vec::new())),
        other => other,
    };
    let mut infos: Vec<TensorInfo> = Vec::new();
    collect_tensor_infos(tree, "", &dir_name, &mut infos)?;
    println!("[convert] Found {} tensors in checkpoint", infos.len());

    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    for info in &infos {
        let Some(canon) = canonical_name(&info.name) else {
            continue;
        };
        if canon.starts_with("bert.pooler.") || canon == "bert.embeddings.position_ids" {
            continue;
        }
        let tensor = read_tensor_from_zip(&mut zip, info)
            .with_context(|| format!("reading tensor {}", info.name))?;
        let tensor = tensor.to_dtype(DType::F32)?.contiguous()?;
        tensors.insert(canon, tensor);
    }
    println!("[convert] Loaded {} inference tensors", tensors.len());

    let folded = fold_norms(&tensors)?;
    println!(
        "[convert] Folded weights: {} output tensors, {} params",
        folded.len(),
        folded.values().map(|t| t.elem_count()).sum::<usize>()
    );
    candle_core::safetensors::save(&folded, out_path)
        .with_context(|| format!("writing {}", out_path.display()))?;
    Ok(())
}

fn collect_tensor_infos(
    obj: Object,
    prefix: &str,
    dir_name: &str,
    out: &mut Vec<TensorInfo>,
) -> Result<()> {
    match obj {
        Object::Dict(entries) => {
            for (k, v) in entries {
                if let Object::Unicode(key) = k {
                    let next = if prefix.is_empty() {
                        key
                    } else {
                        format!("{prefix}.{key}")
                    };
                    collect_tensor_infos(v, &next, dir_name, out)?;
                }
            }
            Ok(())
        }
        other => {
            let name_obj = Object::Unicode(prefix.to_string());
            if let Some(info) = other.into_tensor_info(name_obj, Path::new(dir_name))? {
                out.push(info);
            }
            Ok(())
        }
    }
}

fn read_tensor_from_zip(
    zip: &mut zip::ZipArchive<BufReader<std::fs::File>>,
    info: &TensorInfo,
) -> Result<Tensor> {
    let mut reader = zip
        .by_name(&info.path)
        .with_context(|| format!("missing storage entry {}", info.path))?;
    let start_offset = info.layout.start_offset();
    if start_offset > 0 {
        std::io::copy(
            &mut reader.by_ref().take(start_offset as u64),
            &mut std::io::sink(),
        )?;
    }
    let shape: Vec<usize> = info.layout.shape().dims().to_vec();
    let elem_count = info.layout.shape().elem_count();
    let nbytes = elem_count * info.dtype.size_in_bytes();
    let mut buf = vec![0u8; nbytes];
    reader.read_exact(&mut buf)?;
    let device = Device::Cpu;
    let tensor = match info.dtype {
        DType::F32 => {
            let values: Vec<f32> = buf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Tensor::from_vec(values, shape.clone(), &device)?
        }
        DType::F64 => {
            let values: Vec<f64> = buf
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            Tensor::from_vec(values, shape.clone(), &device)?
        }
        DType::I64 => {
            let values: Vec<i64> = buf
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            Tensor::from_vec(values, shape.clone(), &device)?
        }
        other => bail!("unsupported tensor dtype {other:?} for {}", info.name),
    };
    let rank = shape.len();
    let is_fortran = info.layout.is_fortran_contiguous();
    if rank > 1 && is_fortran {
        let rev_dims: Vec<usize> = shape.iter().rev().cloned().collect();
        let t = tensor.reshape(rev_dims)?;
        let idx: Vec<usize> = (0..rank).rev().collect();
        Ok(t.permute(idx)?)
    } else {
        Ok(tensor)
    }
}

fn canonical_name(raw: &str) -> Option<String> {
    let (module, mut rest) = raw.split_once('.')?;
    if !KEEP_MODULES.contains(&module) {
        return None;
    }
    while let Some(stripped) = rest.strip_prefix("module.") {
        rest = stripped;
    }
    if module == "diffusion" {
        let tail = rest.strip_prefix("diffusion.").unwrap_or(rest);
        if !tail.starts_with("net.") {
            return None;
        }
        return Some(format!("diffusion.{tail}"));
    }
    Some(format!("{module}.{rest}"))
}

fn fold_norms(tensors: &HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
    let device = Device::Cpu;
    let _ = device;
    let mut out: HashMap<String, Tensor> = HashMap::new();
    let mut handled: HashSet<String> = HashSet::new();

    // weight_norm: g * v / ||v|| per dim 0
    for (name, g) in tensors {
        if let Some(base) = name.strip_suffix(".weight_g") {
            let v = tensors
                .get(&format!("{base}.weight_v"))
                .ok_or_else(|| anyhow!("missing {base}.weight_v for {name}"))?;
            let d0 = v.dims()[0];
            let v_flat = v.flatten_from(1)?;
            let norm = v_flat.sqr()?.sum_keepdim(1)?.sqrt()?;
            let mut shape = vec![d0];
            shape.extend(std::iter::repeat(1).take(v.rank() - 1));
            let norm = norm.reshape(shape)?;
            let w = g.broadcast_mul(v)?.broadcast_div(&norm)?;
            out.insert(format!("{base}.weight"), w.contiguous()?);
            handled.insert(name.clone());
            handled.insert(format!("{base}.weight_v"));
        }
    }
    // spectral_norm: weight_orig / (u^T W v)
    for (name, w) in tensors {
        if let Some(base) = name.strip_suffix(".weight_orig") {
            let u = tensors
                .get(&format!("{base}.weight_u"))
                .ok_or_else(|| anyhow!("missing {base}.weight_u for {name}"))?;
            let v = tensors
                .get(&format!("{base}.weight_v"))
                .ok_or_else(|| anyhow!("missing {base}.weight_v for {name}"))?;
            let w_mat = w.flatten_from(1)?;
            let mv = w_mat.matmul(&v.unsqueeze(1)?)?.squeeze(1)?;
            let sigma = (u * &mv)?.sum_all()?;
            let folded = w.broadcast_div(&sigma)?;
            out.insert(format!("{base}.weight"), folded.contiguous()?);
            handled.insert(name.clone());
            handled.insert(format!("{base}.weight_u"));
            handled.insert(format!("{base}.weight_v"));
        }
    }
    for (name, tensor) in tensors {
        if handled.contains(name)
            || name.ends_with(".weight_g")
            || name.ends_with(".weight_v")
            || name.ends_with(".weight_orig")
            || name.ends_with(".weight_u")
        {
            continue;
        }
        out.insert(name.clone(), tensor.contiguous()?);
    }
    Ok(out)
}
