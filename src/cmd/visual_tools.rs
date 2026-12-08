//! Visual observations for the native run loop only. No desktop capture.
use crate::protocol::{ToolCall, ToolResult, ToolSpec};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub(super) const MAX_IMAGES_PER_TURN: usize = 4;
const MAX_IMAGE_BYTES: u64 = 8 * 1024 * 1024;
const CAPTURE_SCRIPT: &str = include_str!("visual_capture.py");

pub(super) fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "view_image".into(),
            description: "Inspect an existing image inside the workspace. The controller attaches the actual image to the next message; it is not a textual description. Use a separate visual-tool turn, and inspect the returned image before deciding what to change. PNG, JPG, JPEG, GIF, WEBP; max 8 MiB.".into(),
            input_schema: json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}),
        },
        ToolSpec {
            name: "screenshot_page".into(),
            description: "Capture a running local web page in an independent headless Chromium session. No desktop, personal Chrome tabs, login cookies or mouse are used. Start the project's dev server first. Only http(s)://localhost, 127.0.0.1 or [::1]; external resources are blocked on a best-effort basis. The actual PNG is attached to the next message. Use a separate visual-tool turn (no large read_file outputs in that turn). Defaults: 1440x900, wait 500ms after navigation. A fresh browser is opened and closed per call. Do not start a visible browser or use desktop screenshot tools.".into(),
            input_schema: json!({"type":"object","properties":{
                "url":{"type":"string"},
                "width":{"type":"integer","minimum":320,"maximum":1920,"default":1440},
                "height":{"type":"integer","minimum":320,"maximum":1600,"default":900},
                "wait_ms":{"type":"integer","minimum":0,"maximum":5000,"default":500}
            },"required":["url"],"additionalProperties":false}),
        },
    ]
}

pub(super) fn is_visual(name: &str) -> bool {
    matches!(name, "view_image" | "screenshot_page")
}

// Own the private staging directory until the channel finishes its logical send,
// including retries. The model never chooses the temporary path.
pub(super) struct Attachment {
    dir: PathBuf,
    pub(super) path: PathBuf,
}
impl Drop for Attachment {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}
impl Attachment {
    fn new(index: usize, extension: &str) -> Result<Self> {
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(|e| anyhow!("cannot create private image directory: {e}"))?;
        let suffix: String = random.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join("");
        let dir = fs::canonicalize(std::env::temp_dir())?.join(format!("cgu-visual-{suffix}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&dir)?;
        let path = dir.join(format!("visual-{index:02}.{extension}"));
        Ok(Self { dir, path })
    }
    pub(super) fn upload_path(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
    fn name(&self) -> String {
        self.path.file_name().unwrap_or_default().to_string_lossy().into_owned()
    }
}

fn string_arg<'a>(input: &'a Value, key: &str) -> Result<&'a str> {
    input.get(key).and_then(Value::as_str).filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow!("missing or invalid string: {key}"))
}
fn int_arg(input: &Value, key: &str, default: u64, min: u64, max: u64) -> Result<u64> {
    match input.get(key) {
        None => Ok(default),
        Some(v) => v.as_u64().filter(|n| (*n >= min) && (*n <= max))
            .ok_or_else(|| anyhow!("{key} must be an integer in {min}..={max}")),
    }
}
fn validate_keys(input: &Value, allowed: &[&str]) -> Result<()> {
    let obj = input.as_object().ok_or_else(|| anyhow!("input must be an object"))?;
    if let Some(key) = obj.keys().find(|k| !allowed.contains(&k.as_str())) {
        bail!("unexpected input key: {key}");
    }
    Ok(())
}

fn resolve_image(cwd: &Path, path: &str) -> Result<PathBuf> {
    let root = cwd.canonicalize().context("resolving workspace")?;
    let requested = Path::new(path);
    if requested.is_absolute() || requested.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        bail!("image path must be workspace-relative, without '..'");
    }
    let full = root.join(requested).canonicalize().context("image not found")?;
    if !full.starts_with(&root) || !full.is_file() {
        bail!("image must be a regular file inside the workspace");
    }
    Ok(full)
}
fn image_kind(path: &Path) -> Result<String> {
    let kind = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if !matches!(kind.as_str(), "png" | "jpg" | "jpeg" | "gif" | "webp") {
        bail!("unsupported image format");
    }
    Ok(kind)
}
fn signature_ok(kind: &str, data: &[u8]) -> bool {
    match kind {
        "png" => data.starts_with(b"\x89PNG\r\n\x1a\n"),
        "jpg" | "jpeg" => data.starts_with(b"\xff\xd8\xff"),
        "gif" => data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a"),
        "webp" => data.starts_with(b"RIFF") && data.get(8..12) == Some(&b"WEBP"[..]),
        _ => false,
    }
}
fn read_image(path: &Path, kind: &str) -> Result<Vec<u8>> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_IMAGE_BYTES {
        bail!("image must be a nonempty regular file no larger than 8 MiB");
    }
    let mut bytes = Vec::new();
    file.take(MAX_IMAGE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_IMAGE_BYTES || !signature_ok(kind, &bytes) {
        bail!("image exceeds size limit or does not match its format");
    }
    Ok(bytes)
}
fn view(input: &Value, cwd: &Path, index: usize) -> Result<(Attachment, String)> {
    validate_keys(input, &["path"])?;
    let path = resolve_image(cwd, string_arg(input, "path")?)?;
    let kind = image_kind(&path)?;
    let bytes = read_image(&path, &kind)?;
    let attachment = Attachment::new(index, &kind)?;
    fs::write(&attachment.path, bytes)?;
    Ok((attachment, "Workspace image captured.".into()))
}

fn python_bin() -> PathBuf {
    if let Some(p) = std::env::var_os("CGU_PLAYWRIGHT_PYTHON") {
        return PathBuf::from(p);
    }
    if let Some(home) = std::env::var_os("HOME") {
        let path = PathBuf::from(home).join(".local/share/cgu-visual/venv/bin/python");
        if path.is_file() { return path; }
    }
    PathBuf::from("python3")
}
fn screenshot(input: &Value, index: usize) -> Result<(Attachment, String)> {
    validate_keys(input, &["url", "width", "height", "wait_ms"])?;
    let url = string_arg(input, "url")?;
    if url.len() > 4096 { bail!("URL too long"); }
    let width = int_arg(input, "width", 1440, 320, 1920)?;
    let height = int_arg(input, "height", 900, 320, 1600)?;
    let wait = int_arg(input, "wait_ms", 500, 0, 5000)?;
    if !cfg!(target_os = "linux") { bail!("screenshot_page currently requires Linux"); }
    let attachment = Attachment::new(index, "png")?;
    let request = json!({"url":url,"width":width,"height":height,"wait_ms":wait,"output":attachment.path});
    let mut command = Command::new("timeout");
    command.args(["--kill-after=5s", "50s"]).arg(python_bin())
        .args(["-I", "-c", CAPTURE_SCRIPT]).arg(request.to_string())
        .current_dir(&attachment.dir).stdin(Stdio::null()).env_clear();
    // Do not pass project secrets, display/session handles, or user profile flags
    // to the helper. HOME and cache path locate the browser installed by the user.
    for key in ["PATH", "HOME", "XDG_CACHE_HOME", "PLAYWRIGHT_BROWSERS_PATH", "CGU_SCREENSHOT_CHROME"] {
        if let Some(value) = std::env::var_os(key) { command.env(key, value); }
    }
    let output = command.output().context("starting headless screenshot helper (Python, Playwright, GNU timeout required)")?;
    if !output.status.success() {
        let detail = String::from_utf8_lossy(&output.stderr);
        let detail: String = detail.chars().take(1200).collect();
        bail!("headless screenshot failed ({}): {}", output.status, detail.trim());
    }
    read_image(&attachment.path, "png")?;
    Ok((attachment, format!("Headless local page screenshot, viewport {width}x{height}.")))
}

fn approve(call: &ToolCall) -> Result<()> {
    eprint!("[approval required] {} {}: capture/read and upload image to ChatGPT — allow? [y/N] ", call.name, call.input);
    std::io::stderr().flush()?;
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    if !matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
        bail!("visual tool denied by user");
    }
    Ok(())
}

pub(super) fn execute(call: &ToolCall, cwd: &Path, auto_approve: bool, attachments: &mut Vec<Attachment>) -> ToolResult {
    let result = (|| -> Result<String> {
        if attachments.len() >= MAX_IMAGES_PER_TURN { bail!("max four images per turn; request remaining images next turn"); }
        if !auto_approve { approve(call)?; }
        let index = attachments.len() + 1;
        let (attachment, description) = match call.name.as_str() {
            "view_image" => view(&call.input, cwd, index)?,
            "screenshot_page" => screenshot(&call.input, index)?,
            _ => bail!("unknown visual tool"),
        };
        let content = format!("{description} Inspect attached image `{}` (attachment {index}) in this message. Do not infer the image from its filename.", attachment.name());
        attachments.push(attachment);
        Ok(content)
    })();
    match result {
        Ok(content) => ToolResult { id: call.id.clone(), ok: true, content },
        Err(error) => ToolResult { id: call.id.clone(), ok: false, content: format!("{error:#}") },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn visual_catalog_has_only_two_known_tools() {
        let entries = specs();
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().all(|t| is_visual(&t.name)));
        assert!(!is_visual("bash"));
    }
    #[test]
    fn bounds_and_keys_are_checked() {
        assert_eq!(int_arg(&json!({}), "width", 1440, 320, 1920).unwrap(), 1440);
        assert!(int_arg(&json!({"width":99999}), "width", 1440, 320, 1920).is_err());
        assert!(int_arg(&json!({"width":"800"}), "width", 1440, 320, 1920).is_err());
        assert!(validate_keys(&json!({"output":"/etc/passwd"}), &["url"]).is_err());
    }
    #[test]
    fn path_and_image_validation() {
        let stage = Attachment::new(1, "png").unwrap();
        fs::write(&stage.path, b"\x89PNG\r\n\x1a\nexample").unwrap();
        assert!(resolve_image(&stage.dir, "visual-01.png").is_ok());
        assert!(resolve_image(&stage.dir, "../secret.png").is_err());
        assert!(resolve_image(&stage.dir, "/etc/passwd").is_err());
        assert!(read_image(&stage.path, "png").is_ok());
        assert!(read_image(&stage.path, "jpg").is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc/passwd", stage.dir.join("escape.png")).unwrap();
            assert!(resolve_image(&stage.dir, "escape.png").is_err());
        }
        let dir = stage.dir.clone();
        drop(stage);
        assert!(!dir.exists());
    }
    #[test]
    fn visual_result_correlates_image_and_id() {
        let stage = Attachment::new(1, "png").unwrap();
        fs::write(&stage.path, b"\x89PNG\r\n\x1a\nexample").unwrap();
        let call = ToolCall { id: "shot1".into(), name: "view_image".into(), input: json!({"path":"visual-01.png"}) };
        let mut images = Vec::new();
        let result = execute(&call, &stage.dir, true, &mut images);
        assert!(result.ok);
        assert_eq!(result.id, "shot1");
        assert!(result.content.contains("visual-01.png"));
        assert_eq!(images.len(), 1);
        assert!(images[0].path.is_file());
    }
}
