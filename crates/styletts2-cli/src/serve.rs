//! `styletts2-rs serve` — HTTP server compatible with `watcher.py`:
//!   POST/PUT /tts        {"chatmessage": "...", "no_save": false} -> audio/wav
//!   GET      /settings   current TTS settings as JSON
//!   POST     /settings   update settings (persisted to settings.ini)
//!
//! The model and the reference-voice style vector are computed once at startup
//! and kept in memory, so each request only pays for synthesis.

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use styletts2::StyleTts2Model;

#[derive(Debug, Clone)]
pub struct Settings {
    pub diffusion_steps: usize,
    pub embedding_scale: f64,
    pub alpha: f64,
    pub beta: f64,
    pub sample_rate: u32,
    pub seed: u64,
    pub reference_voice: String,
    pub copy_to: String,
    pub copy_enabled: bool,
    pub push_url: String,
    pub host: String,
    pub port: u16,
    pub debug: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            diffusion_steps: 10,
            embedding_scale: 1.0,
            alpha: 0.05,
            beta: 0.7,
            sample_rate: 24000,
            seed: 42,
            reference_voice: String::new(),
            copy_to: String::new(),
            copy_enabled: false,
            push_url: String::new(),
            host: "127.0.0.1".into(),
            port: 13300,
            debug: false,
        }
    }
}

fn parse_ini(path: &Path) -> Result<Vec<(String, String)>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading settings file {}", path.display()))?;
    let mut section = String::new();
    let mut out = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            out.push((format!("{}.{}", section, k.trim()), v.trim().to_string()));
        }
    }
    Ok(out)
}

fn get_ini<'a>(entries: &'a [(String, String)], key: &str) -> Option<&'a str> {
    entries
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

impl Settings {
    pub fn load(path: &Path) -> Result<Self> {
        let entries = parse_ini(path)?;
        let req = |key: &str| -> Result<&str> {
            get_ini(&entries, key)
                .ok_or_else(|| anyhow::anyhow!("missing setting '{key}' in {}", path.display()))
        };
        Ok(Self {
            diffusion_steps: req("TTS.diffusion_steps")?.parse()?,
            embedding_scale: req("TTS.embedding_scale")?.parse()?,
            alpha: req("TTS.alpha")?.parse()?,
            beta: req("TTS.beta")?.parse()?,
            sample_rate: req("TTS.sample_rate")?.parse()?,
            seed: req("TTS.seed")?.parse()?,
            reference_voice: req("TTS.reference_voice")?.to_string(),
            copy_to: get_ini(&entries, "TTS.copy_to").unwrap_or("").to_string(),
            copy_enabled: get_ini(&entries, "TTS.copy_enabled")
                .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
                .unwrap_or(false),
            push_url: get_ini(&entries, "TTS.push_url").unwrap_or("").to_string(),
            host: req("Server.host")?.to_string(),
            port: req("Server.port")?.parse()?,
            debug: get_ini(&entries, "Server.debug")
                .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
                .unwrap_or(false),
        })
    }

    fn tts_pairs(&self) -> Vec<(&'static str, String)> {
        vec![
            ("diffusion_steps", self.diffusion_steps.to_string()),
            ("embedding_scale", self.embedding_scale.to_string()),
            ("alpha", self.alpha.to_string()),
            ("beta", self.beta.to_string()),
            ("sample_rate", self.sample_rate.to_string()),
            ("seed", self.seed.to_string()),
            ("reference_voice", self.reference_voice.clone()),
            ("copy_to", self.copy_to.clone()),
            ("copy_enabled", self.copy_enabled.to_string()),
            ("push_url", self.push_url.clone()),
        ]
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut text = std::fs::read_to_string(path).unwrap_or_default();
        let mut lines: Vec<String> = text.lines().map(|l| l.to_string()).collect();
        let mut section = String::new();
        for (key, value) in self.tts_pairs() {
            set_ini_line(&mut lines, "TTS", &key, &value, &mut section);
        }
        text = lines.join("\n");
        if !text.ends_with('\n') {
            text.push('\n');
        }
        std::fs::write(path, text)?;
        Ok(())
    }
}

/// Replaces `key = value` inside `[section]` (preserving comments and other lines).
fn set_ini_line(
    lines: &mut Vec<String>,
    target_section: &str,
    key: &str,
    value: &str,
    _state: &mut String,
) {
    let mut section = String::new();
    let mut section_start: Option<usize> = None;
    let mut section_end: Option<usize> = None;
    for (i, raw) in lines.iter().enumerate() {
        let line = raw.trim();
        if line.starts_with('[') && line.ends_with(']') {
            if section.eq_ignore_ascii_case(target_section) && section_end.is_none() {
                section_end = Some(i);
            }
            section = line[1..line.len() - 1].trim().to_string();
            if section.eq_ignore_ascii_case(target_section) && section_start.is_none() {
                section_start = Some(i);
            }
            continue;
        }
        if section.eq_ignore_ascii_case(target_section) {
            if let Some((k, _)) = line.split_once('=') {
                if k.trim().eq_ignore_ascii_case(key) {
                    lines[i] = format!("{key} = {value}");
                    return;
                }
            }
        }
    }
    match section_start {
        Some(start) => {
            let insert_at = section_end.unwrap_or(lines.len());
            let _ = start;
            lines.insert(insert_at, format!("{key} = {value}"));
        }
        None => {
            if !lines.is_empty() && !lines.last().map(|l| l.trim().is_empty()).unwrap_or(true) {
                lines.push(String::new());
            }
            lines.push(format!("[{target_section}]"));
            lines.push(format!("{key} = {value}"));
        }
    }
}

#[derive(Deserialize)]
struct TtsRequest {
    chatmessage: Option<String>,
    #[serde(default)]
    no_save: bool,
}

struct ServerState {
    model: StyleTts2Model,
    device: Device,
    settings_path: PathBuf,
    settings: Settings,
    ref_style: Tensor,
    output_dir: PathBuf,
}

impl ServerState {
    fn compute_ref_style(&self) -> Result<Tensor> {
        let p = Path::new(&self.settings.reference_voice);
        styletts2::compute_style(&self.model, p, &self.device)
            .with_context(|| format!("computing style from reference voice {}", p.display()))
    }
}

fn header(name: &str, value: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(name.as_bytes(), value.as_bytes()).unwrap()
}

fn respond_json(request: tiny_http::Request, status: u16, body: serde_json::Value) -> Result<()> {
    let bytes = serde_json::to_vec(&body)?;
    let response = tiny_http::Response::from_data(bytes)
        .with_status_code(status)
        .with_header(header("Content-Type", "application/json"))
        .with_header(header("Access-Control-Allow-Origin", "*"));
    request.respond(response)?;
    Ok(())
}

fn respond_cors_preflight(request: tiny_http::Request) {
    let response = tiny_http::Response::empty(204)
        .with_header(header("Access-Control-Allow-Origin", "*"))
        .with_header(header(
            "Access-Control-Allow-Methods",
            "GET, POST, PUT, OPTIONS",
        ))
        .with_header(header("Access-Control-Allow-Headers", "Content-Type"));
    let _ = request.respond(response);
}

fn settings_json(s: &Settings) -> serde_json::Value {
    serde_json::json!({
        "diffusion_steps": s.diffusion_steps,
        "embedding_scale": s.embedding_scale,
        "alpha": s.alpha,
        "beta": s.beta,
        "sample_rate": s.sample_rate,
        "seed": s.seed,
        "reference_voice": s.reference_voice,
        "copy_to": s.copy_to,
        "copy_enabled": s.copy_enabled,
        "push_url": s.push_url,
    })
}

pub fn run(
    model_dir: &Path,
    device: &Device,
    settings_path: &Path,
    output_dir: Option<PathBuf>,
) -> Result<()> {
    let settings = Settings::load(settings_path)?;
    println!("--- Initializing StyleTTS 2 server ---");
    let t0 = Instant::now();
    let model = StyleTts2Model::load(&model_dir.join("model.safetensors"), device)
        .with_context(|| format!("loading model from {}", model_dir.display()))?;
    println!("model loaded in {:.2}s", t0.elapsed().as_secs_f64());
    let t1 = Instant::now();
    let ref_path = PathBuf::from(&settings.reference_voice);
    let ref_style = styletts2::compute_style(&model, &ref_path, device).with_context(|| {
        format!(
            "computing style from reference voice {} (path is relative to the current directory)",
            ref_path.display()
        )
    })?;
    println!(
        "reference style computed from {:?} in {:.2}s",
        settings.reference_voice,
        t1.elapsed().as_secs_f64()
    );

    let output_dir = output_dir.unwrap_or_else(|| PathBuf::from("tts_output"));
    let addr = format!("{}:{}", settings.host, settings.port);
    let state = ServerState {
        model,
        device: device.clone(),
        settings_path: settings_path.to_path_buf(),
        settings,
        ref_style,
        output_dir,
    };

    let server =
        tiny_http::Server::http(&addr).map_err(|e| anyhow::anyhow!("cannot bind {addr}: {e}"))?;
    println!("--- Starting StyleTTS 2 Server on http://{addr} ---");
    println!(" -> Endpoint: /tts (expects JSON {{'chatmessage': '...'}})");
    println!(" -> Settings: GET/POST /settings");
    let mut state = state;

    for mut request in server.incoming_requests() {
        let method = request.method().as_str().to_ascii_uppercase();
        let raw_url = request.url().to_string();
        let path = raw_url.split('?').next().unwrap_or("").to_string();
        if method == "OPTIONS" {
            respond_cors_preflight(request);
            continue;
        }
        let mut body = Vec::new();
        if let Err(e) = request.as_reader().read_to_end(&mut body) {
            eprintln!("failed to read request body: {e}");
            continue;
        }
        if state.settings.debug {
            println!("[debug] {method} {path} ({} bytes)", body.len());
        }
        match (method.as_str(), path.as_str()) {
            ("POST", "/tts") | ("PUT", "/tts") => {
                if let Err(e) = handle_tts(&mut state, request, &body) {
                    eprintln!("tts error: {e:#}");
                }
            }
            ("GET", "/settings") => {
                let json = settings_json(&state.settings);
                if let Err(e) = respond_json(request, 200, json) {
                    eprintln!("settings response error: {e:#}");
                }
            }
            ("POST", "/settings") => {
                if let Err(e) = handle_settings_update(&mut state, request, &body) {
                    eprintln!("settings update error: {e:#}");
                }
            }
            _ => {
                let _ = respond_json(
                    request,
                    404,
                    serde_json::json!({"error": format!("not found: {method} {path}")}),
                );
            }
        }
    }
    Ok(())
}

fn handle_tts(state: &mut ServerState, request: tiny_http::Request, body: &[u8]) -> Result<()> {
    let t_start = Instant::now();
    let req: TtsRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(_) => {
            return respond_json(
                request,
                400,
                serde_json::json!({"error": "Request must be JSON"}),
            );
        }
    };
    let text = match req.chatmessage {
        Some(t) if !t.trim().is_empty() => t,
        _ => {
            return respond_json(
                request,
                400,
                serde_json::json!({"error": "Missing 'chatmessage' field in JSON payload"}),
            );
        }
    };
    println!("\n--- New TTS Request Received ---");
    println!(
        "Synthesizing: '{}...'",
        &text.chars().take(100).collect::<String>()
    );

    let opts = styletts2::SynthesizeOptions {
        diffusion_steps: state.settings.diffusion_steps,
        embedding_scale: state.settings.embedding_scale,
        alpha: state.settings.alpha,
        beta: state.settings.beta,
        trim_end: 50,
    };
    let mut noise = styletts2::rng::SeededNoise::new(state.settings.seed);
    let wav = match styletts2::synthesize(&state.model, &text, &state.ref_style, &opts, &mut noise)
    {
        Ok(w) => w,
        Err(e) => {
            eprintln!("Error during synthesis: {e:#}");
            return respond_json(
                request,
                500,
                serde_json::json!({"error": "Internal server error during audio generation"}),
            );
        }
    };
    let wav_bytes = styletts2::audio::encode_wav(&wav, styletts2::audio::TARGET_SR)?;
    let audio_s = wav.len() as f64 / styletts2::audio::TARGET_SR as f64;
    println!(
        "Synthesis complete: {:.2}s audio, {} bytes wav, {:.2}s wall (RTF {:.2})",
        audio_s,
        wav_bytes.len(),
        t_start.elapsed().as_secs_f64(),
        t_start.elapsed().as_secs_f64() / audio_s.max(1e-6)
    );

    if !req.no_save {
        let tts_output_folder = &state.output_dir;
        std::fs::create_dir_all(tts_output_folder)?;
        let output_filepath = tts_output_folder.join("server_output.wav");
        let write_res = std::fs::write(&output_filepath, &wav_bytes);
        match &write_res {
            Ok(()) => println!("Saved StyleTTS 2 audio to: {}", output_filepath.display()),
            Err(e) => println!("Failed to save {}: {e}", output_filepath.display()),
        }
        if state.settings.copy_enabled {
            if !state.settings.copy_to.is_empty() {
                let dest = Path::new(&state.settings.copy_to).join("server_output.wav");
                match std::fs::copy(&output_filepath, &dest) {
                    Ok(_) => println!("Copied audio to network share: {}", dest.display()),
                    Err(e) => println!(
                        "Failed to copy audio to network share '{}': {e}",
                        dest.display()
                    ),
                }
            }
        } else if !state.settings.push_url.is_empty() {
            let url = state.settings.push_url.clone();
            match ureq::post(&url)
                .set("Content-Type", "application/octet-stream")
                .timeout(Duration::from_secs(5))
                .send_bytes(&wav_bytes)
            {
                Ok(resp) => println!(
                    "Pushed audio to watcher: {} (status {})",
                    url,
                    resp.status()
                ),
                Err(e) => println!("Failed to push audio to watcher '{url}': {e}"),
            }
        }
    }

    let response = tiny_http::Response::from_data(wav_bytes)
        .with_status_code(200)
        .with_header(header("Content-Type", "audio/wav"))
        .with_header(header("Access-Control-Allow-Origin", "*"));
    request.respond(response)?;
    Ok(())
}

fn handle_settings_update(
    state: &mut ServerState,
    request: tiny_http::Request,
    body: &[u8],
) -> Result<()> {
    let data: serde_json::Value = match serde_json::from_slice(body) {
        Ok(d) => d,
        Err(_) => {
            return respond_json(
                request,
                400,
                serde_json::json!({"error": "Request must be JSON"}),
            );
        }
    };
    let Some(obj) = data.as_object() else {
        return respond_json(
            request,
            400,
            serde_json::json!({"error": "Request must be a JSON object"}),
        );
    };
    let old_reference = state.settings.reference_voice.clone();
    let s = &mut state.settings;
    if let Some(v) = obj.get("diffusion_steps").and_then(|v| v.as_u64()) {
        s.diffusion_steps = v as usize;
    }
    if let Some(v) = obj.get("embedding_scale").and_then(|v| v.as_f64()) {
        s.embedding_scale = v;
    }
    if let Some(v) = obj.get("alpha").and_then(|v| v.as_f64()) {
        s.alpha = v;
    }
    if let Some(v) = obj.get("beta").and_then(|v| v.as_f64()) {
        s.beta = v;
    }
    if let Some(v) = obj.get("sample_rate").and_then(|v| v.as_u64()) {
        s.sample_rate = v as u32;
    }
    if let Some(v) = obj.get("seed").and_then(|v| v.as_u64()) {
        s.seed = v;
    }
    if let Some(v) = obj.get("reference_voice").and_then(|v| v.as_str()) {
        s.reference_voice = v.to_string();
    }
    if let Some(v) = obj.get("copy_to").and_then(|v| v.as_str()) {
        s.copy_to = v.to_string();
    }
    if let Some(v) = obj.get("copy_enabled").and_then(|v| v.as_bool()) {
        s.copy_enabled = v;
    }
    if let Some(v) = obj.get("push_url").and_then(|v| v.as_str()) {
        s.push_url = v.to_string();
    }

    // Recompute the reference style if the reference voice changed.
    if state.settings.reference_voice != old_reference {
        match state.compute_ref_style() {
            Ok(style) => {
                state.ref_style = style;
                println!("Reference voice changed, style recomputed.");
            }
            Err(e) => {
                eprintln!("Failed to recompute style for new reference voice: {e:#}");
                return respond_json(
                    request,
                    500,
                    serde_json::json!({"error": format!("Failed to load reference voice: {e:#}")}),
                );
            }
        }
    }

    let settings_path = state.settings_path.clone();
    if let Err(e) = state.settings.save(&settings_path) {
        return respond_json(
            request,
            500,
            serde_json::json!({"error": format!("Failed to save settings: {e:#}")}),
        );
    }
    respond_json(
        request,
        200,
        serde_json::json!({"status": "ok", "message": "Settings updated"}),
    )
}
