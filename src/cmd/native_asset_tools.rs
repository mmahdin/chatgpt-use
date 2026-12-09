//! Publish a downloaded native image to a model-selected, unused workspace path.
use super::run_session::Session;
use crate::cli::PermissionMode;
use crate::protocol::{ToolCall, ToolResult, ToolSpec};
use anyhow::{anyhow,bail,Context,Result};
use serde_json::{json,Value};
use std::{io::Write,process::Command};

pub(super) fn available(permission: PermissionMode) -> bool {
    cfg!(target_os="linux") && permission != PermissionMode::Safe
}

pub(super) fn spec() -> ToolSpec {
    ToolSpec {
        name:"save_generated_image".into(),
        description:"Copy an already-generated native ChatGPT image from this run's private asset store to a new workspace-relative file. The controller supplies an image id after generation; use that exact id. Choose the location appropriate to the existing project and an extension matching the actual format. Does not generate a new image or overwrite existing files. After success, update the project to use the returned path and verify with view_image or screenshot_page if useful.".into(),
        input_schema:json!({"type":"object","properties":{"id":{"type":"string"},"path":{"type":"string"}},"required":["id","path"],"additionalProperties":false}),
    }
}

fn save(call: &ToolCall, session: &Session) -> Result<String> {
    if !available(session.permission()?) {bail!("saving generated images is not allowed in this permission mode or OS");}
    let input=call.input.as_object().ok_or_else(||anyhow!("input must be an object"))?;
    if input.keys().any(|k| !matches!(k.as_str(),"id"|"path")) {bail!("unexpected image installation argument");}
    let id=input.get("id").and_then(Value::as_str).ok_or_else(||anyhow!("missing image id"))?;
    let path=input.get("path").and_then(Value::as_str).filter(|p|!p.is_empty() && p.len()<=4096 && !p.contains('\0')).ok_or_else(||anyhow!("missing or invalid output path"))?;
    let (source,asset)=session.saved_asset(id)?;
    if !session.auto_approve() {
        eprint!("[approval required] save generated image to {path:?} — allow? [y/N] ");
        std::io::stderr().flush()?;
        let mut answer=String::new();std::io::stdin().read_line(&mut answer)?;
        if !matches!(answer.trim().to_ascii_lowercase().as_str(),"y"|"yes") {bail!("image installation denied by user");}
    }
    let output=Command::new("python3").args(["-I","-c",include_str!("native_image_install.py")])
        .arg(session.cwd()).arg(source).arg(&asset.sha256).arg(path)
        .output().context("starting local Python image installer")?;
    if !output.status.success() {bail!("local image installer failed");}
    let res:Value=serde_json::from_slice(&output.stdout).context("invalid local image installer output")?;
    if res.get("ok").and_then(Value::as_bool)!=Some(true) {bail!("{}",res.get("error").and_then(Value::as_str).unwrap_or("image installation failed"));}
    eprintln!("[image] installed {path:?}");
    Ok(res.to_string())
}

pub(super) fn execute(call:&ToolCall, session:&Session) -> ToolResult {
    match save(call,session) {
        Ok(content)=>ToolResult{id:call.id.clone(),ok:true,content},
        Err(e)=>ToolResult{id:call.id.clone(),ok:false,content:format!("{e:#}")},
    }
}
