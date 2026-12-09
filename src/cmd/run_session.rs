//! Durable native-run checkpoints. A crash while a tool may be executing or a
//! message may have been submitted is deliberately NOT automatically replayable.
use crate::channel::{channel_error, Channel, ChannelOptions, GeneratedAsset, Submitted};
use crate::cli::{PermissionMode, RunArgs};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Phase { New, Ready, Executing, Pending, Sending, NotSent, Uncertain, Idle }

#[derive(Debug, Serialize, Deserialize)]
struct Pending { text: String, images: Vec<PathBuf>, image_dir: Option<String> }

#[derive(Debug, Serialize, Deserialize)]
struct State {
    version: u32,
    cwd: PathBuf,
    profile: String,
    browser_session: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    effort: Option<String>,
    project: String,
    timeout_secs: u64,
    max_steps: u32,
    approve: bool,
    permission: String,
    phase: Phase,
    conversation: Option<String>,
    anchor: Option<String>,
    reply: String,
    step: u32,
    #[serde(default)]
    repair_attempts: u8,
    pending: Option<Pending>,
    #[serde(default)]
    generated_assets: Vec<GeneratedAsset>,
    #[serde(default)]
    image_notice: Vec<GeneratedAsset>,
}

pub(super) struct Session { dir: PathBuf, state: State, _lock: File }

fn private_file(path: &Path) -> Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).read(true).create_new(true);
    #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; opts.mode(0o600); }
    Ok(opts.open(path)?)
}

fn random_id() -> Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| anyhow!("checkpoint entropy: {e}"))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(""))
}
fn browser_session_for_run(explicit: Option<&str>, id: &str) -> String {
    explicit.map(str::to_owned).unwrap_or_else(|| format!("cgu-run-{id}"))
}
fn valid_id(id: &str) -> bool { id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()) }
fn root() -> PathBuf { crate::ledger::ledger_dir().join("runs") }
fn mode_name(mode: PermissionMode) -> &'static str { match mode { PermissionMode::Safe => "safe", PermissionMode::Trusted => "trusted", PermissionMode::Dangerous => "dangerous" } }
fn parse_mode(s: &str) -> Result<PermissionMode> { match s { "safe" => Ok(PermissionMode::Safe), "trusted" => Ok(PermissionMode::Trusted), "dangerous" => Ok(PermissionMode::Dangerous), _ => bail!("invalid checkpoint permission mode") } }
fn replayable(phase: Phase) -> bool { matches!(phase, Phase::Ready | Phase::Pending | Phase::NotSent | Phase::Idle) }
fn failed_phase(error: &anyhow::Error) -> Phase {
    if channel_error(error).map(|e| e.submitted) == Some(Submitted::No) { Phase::NotSent } else { Phase::Uncertain }
}

impl Session {
    pub(super) fn create(args: &RunArgs, cwd: PathBuf) -> Result<Self> {
        fs::create_dir_all(root())?;
        let id = random_id()?;
        let dir = root().join(&id);
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)] { use std::os::unix::fs::DirBuilderExt; builder.mode(0o700); }
        builder.create(&dir)?;
        let lock = private_file(&dir.join("lock"))?;
        lock.try_lock().map_err(|e| anyhow!("cannot lock run: {e}"))?;
        let state = State { version: 1, cwd, profile: args.channel.profile.clone(), browser_session: Some(browser_session_for_run(args.channel.session.as_deref(), &id)), model: args.channel.model.clone(), effort: args.channel.effort.clone(), project: args.channel.project.clone(), timeout_secs: args.channel.timeout, max_steps: args.max_steps, approve: args.approve, permission: mode_name(args.permission_mode).into(), phase: Phase::New, conversation: None, anchor: None, reply: String::new(), step: 0, repair_attempts: 0, pending: None, generated_assets: Vec::new(), image_notice: Vec::new() };
        let session = Self { dir, state, _lock: lock };
        session.save()?;
        Ok(session)
    }
    pub(super) fn load(id: &str) -> Result<Self> {
        if !valid_id(id) { bail!("invalid run checkpoint id"); }
        let dir = root().join(id);
        let lock = OpenOptions::new().read(true).write(true).open(dir.join("lock"))?;
        lock.try_lock().map_err(|e| anyhow!("run already in use or cannot be locked: {e}"))?;
        let state: State = serde_json::from_slice(&fs::read(dir.join("state.json"))?)?;
        if state.version != 1 { bail!("unsupported run checkpoint version"); }
        if !replayable(state.phase) { bail!("checkpoint phase {:?}: tool execution or submission is not proven safe to replay. Inspect the saved state and conversation; no automatic replay", state.phase); }
        if state.conversation.is_none() || state.anchor.is_none() { bail!("checkpoint has no verified conversation/reply identity; cannot recover automatically"); }
        parse_mode(&state.permission)?;
        if state.cwd.canonicalize()? != state.cwd { bail!("saved workspace moved or changed identity"); }
        Ok(Self { dir, state, _lock: lock })
    }
    fn save(&self) -> Result<()> {
        let tmp = self.dir.join(format!("state-{}.tmp", random_id()?));
        let mut f = private_file(&tmp)?;
        f.write_all(&serde_json::to_vec_pretty(&self.state)?)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, self.dir.join("state.json"))?;
        #[cfg(unix)] File::open(&self.dir)?.sync_all()?;
        Ok(())
    }
    pub(super) fn id(&self) -> &str { self.dir.file_name().and_then(|s| s.to_str()).expect("generated id") }
    pub(super) fn phase(&self) -> Phase { self.state.phase }
    pub(super) fn cwd(&self) -> &Path { &self.state.cwd }
    pub(super) fn checkpoint_dir(&self) -> &Path { &self.dir }
    pub(super) fn image_notice(&self) -> &[GeneratedAsset] { &self.state.image_notice }
    pub(super) fn saved_asset(&self, id: &str) -> Result<(PathBuf, &GeneratedAsset)> {
        if id.len()!=64 || !id.bytes().all(|b| b.is_ascii_hexdigit()) { bail!("invalid generated image id"); }
        let asset=self.state.generated_assets.iter().find(|a| a.id==id).ok_or_else(||anyhow!("unknown generated image id in this run"))?;
        if asset.sha256!=id || !matches!(asset.format.as_str(),"png"|"jpg"|"webp") || asset.filename!=format!("{id}.{}",asset.format) {bail!("invalid generated image metadata");}
        let dir=self.dir.canonicalize()?.join("generated");
        if dir.canonicalize()?!=dir {bail!("generated image directory changed");}
        let path=dir.join(&asset.filename);
        if !fs::symlink_metadata(&path)?.file_type().is_file() {bail!("generated image file is missing or unsafe");}
        Ok((path,asset))
    }
    pub(super) fn max_steps(&self) -> u32 { self.state.max_steps }
    pub(super) fn auto_approve(&self) -> bool { !self.state.approve }
    pub(super) fn permission(&self) -> Result<PermissionMode> { parse_mode(&self.state.permission) }
    pub(super) fn reply(&self) -> &str { &self.state.reply }
    pub(super) fn step(&self) -> u32 { self.state.step }
    pub(super) fn repair_attempts(&self) -> u8 { self.state.repair_attempts }
    pub(super) fn prepare_repair(&mut self, reason: &str) -> Result<()> {
        if self.state.phase != Phase::Ready { bail!("repair requires a completed reply"); }
        if self.state.repair_attempts >= crate::protocol::MAX_TOOL_REPLY_REPAIRS {
            bail!("tool-call JSON is still invalid after {} repair attempts; no tools from the rejected reply were executed", self.state.repair_attempts);
        }
        self.state.repair_attempts += 1;
        // Persist the attempt and pending message together, before sending.
        self.prepare(crate::protocol::tool_reply_repair_prompt(reason), &[], false)
    }
    pub(super) fn conversation(&self) -> Option<&str> { self.state.conversation.as_deref() }
    pub(super) fn browser_session(&self) -> &str { self.state.browser_session.as_deref().unwrap_or("chatgpt-web") }
    pub(super) fn channel_options(&self, mut opts: ChannelOptions) -> ChannelOptions {
        opts.profile = self.state.profile.clone(); opts.session = self.state.browser_session.clone(); opts.project = self.state.project.clone(); opts.timeout_secs = self.state.timeout_secs;
        opts.model = self.state.model.clone(); opts.effort = self.state.effort.clone();
        opts
    }
    pub(super) fn verify_recovery(&self, channel: &Channel) -> Result<()> {
        if channel.conversation_id() != self.conversation() { bail!("checkpoint conversation mismatch"); }
        let current = channel.run_anchor(&self.state.reply)?;
        if self.state.anchor.as_deref() != Some(current.as_str()) { bail!("conversation advanced or changed; refusing stale checkpoint"); }
        channel.verify_run_draft_empty()
    }
    pub(super) fn begin_tools(&mut self, step: u32) -> Result<()> {
        self.state.step = step;
        self.state.repair_attempts = 0;
        self.state.phase = Phase::Executing;
        self.save()
    }
    pub(super) fn prepare(&mut self, text: String, paths: &[String], reset_steps: bool) -> Result<()> {
        // Copy before publishing a pending batch; visual_tools temporary files can
        // disappear when the process exits, but recovery must retain exact bytes.
        let mut images = Vec::new();
        let image_dir = if paths.is_empty() { None } else { Some(format!("batch-{}", random_id()?)) };
        if let Some(batch) = &image_dir {
            let base = self.dir.join(batch);
            fs::create_dir(&base)?;
            for (index, path) in paths.iter().enumerate() {
                let source = Path::new(path);
                let name = source.file_name().ok_or_else(|| anyhow!("checkpoint image has no filename"))?;
                let ext = source.extension().and_then(|x| x.to_str()).unwrap_or_default().to_ascii_lowercase();
                if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "gif" | "webp") { bail!("invalid checkpoint image extension"); }
                // Keep the actual attachment name in tool-result text. Separate
                // subdirectories also accommodate duplicate input basenames.
                let sub = PathBuf::from(batch).join(index.to_string());
                fs::create_dir(self.dir.join(&sub))?;
                let relative = sub.join(name);
                let mut dest = private_file(&self.dir.join(&relative))?;
                std::io::copy(&mut File::open(source)?, &mut dest)?;
                dest.sync_all()?;
                #[cfg(unix)] File::open(self.dir.join(&sub))?.sync_all()?;
                images.push(relative);
            }
            #[cfg(unix)] File::open(&base)?.sync_all()?;
        }
        if reset_steps { self.state.step = 0; self.state.repair_attempts = 0; }
        self.state.pending = Some(Pending { text, images, image_dir });
        self.state.image_notice.clear();
        self.state.phase = Phase::Pending;
        self.save()
    }
    pub(super) fn send_pending(&mut self, channel: &mut Channel) -> Result<()> {
        if !matches!(self.state.phase, Phase::Pending | Phase::NotSent) { bail!("no safely pending message"); }
        let pending = self.state.pending.as_ref().ok_or_else(|| anyhow!("missing pending message"))?;
        let text = pending.text.clone();
        let batch = pending.image_dir.clone();
        let root = self.dir.canonicalize()?;
        let paths: Vec<String> = pending.images.iter().map(|name| {
            if name.is_absolute() || name.components().count() != 3 || name.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
                bail!("invalid checkpoint image path");
            }
            let path = self.dir.join(name).canonicalize()?;
            if !path.starts_with(&root) || !path.is_file() { bail!("missing or out-of-run checkpoint image"); }
            Ok(path.to_string_lossy().into_owned())
        }).collect::<Result<_>>()?;
        self.state.phase = Phase::Sending;
        self.save()?; // no side effect before this durable transition
        channel.attach_images(paths);
        let sent = channel.send(&text);
        channel.attach_images(Vec::new());
        self.state.conversation = channel.conversation_id().map(str::to_owned);
        match sent {
            Ok(reply) => {
                // The record may lag or differ from the DOM. Normal operation
                // can proceed, but recovery is disabled without an exact anchor.
                let assets = channel.take_generated_reply();
                if assets.is_empty() {
                    let anchor = channel.run_anchor(&reply).ok();
                    if anchor.is_none() { eprintln!("[run] reply identity unavailable; crash recovery for this boundary is disabled"); }
                    self.state.anchor = anchor;
                    self.state.image_notice.clear();
                } else {
                    // The file bytes are already durable. The text-record anchor
                    // cannot prove an image-only reply; never resume this boundary
                    // automatically. A subsequent verified text reply restores it.
                    self.state.anchor = None;
                    for asset in &assets {
                        if !self.state.generated_assets.iter().any(|a| a.id==asset.id) {
                            self.state.generated_assets.push(asset.clone());
                        }
                    }
                    self.state.image_notice = assets;
                    eprintln!("[image] stored generated asset metadata in checkpoint; continuing in the same chat");
                }
                self.state.reply = reply;
                self.state.pending = None;
                self.state.phase = Phase::Ready;
                self.save()?;
                if let Some(name) = batch {
                    if name.starts_with("batch-") && Path::new(&name).components().count() == 1 {
                        let _ = fs::remove_dir_all(self.dir.join(name));
                    }
                }
                Ok(())
            }
            Err(err) => {
                self.state.phase = failed_phase(&err);
                self.save().context("saving failure state; previous sending state remains conservative")?;
                Err(err)
            }
        }
    }
    pub(super) fn finish(&mut self) -> Result<()> { self.state.phase = Phase::Idle; self.save() }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn only_proven_safe_boundaries_can_resume() {
        for p in [Phase::Ready, Phase::Pending, Phase::NotSent, Phase::Idle] { assert!(replayable(p)); }
        for p in [Phase::New, Phase::Executing, Phase::Sending, Phase::Uncertain] { assert!(!replayable(p)); }
    }
    #[test] fn unknown_or_submitted_failure_never_replays() {
        use crate::channel::{ChannelError, ErrorKind};
        for (submitted, phase) in [(Submitted::No, Phase::NotSent), (Submitted::Yes, Phase::Uncertain), (Submitted::Unknown, Phase::Uncertain)] {
            let err: anyhow::Error = ChannelError::new(ErrorKind::NotSubmitted, "test").with_submitted(submitted).into();
            assert_eq!(failed_phase(&err), phase);
        }
        assert_eq!(failed_phase(&anyhow!("untyped")), Phase::Uncertain);
    }
    #[test] fn independent_runs_get_stable_distinct_browser_names() {
        let a = "a".repeat(32);
        let b = "b".repeat(32);
        let first = browser_session_for_run(None, &a);
        assert_eq!(first, format!("cgu-run-{a}"));
        assert_eq!(first, browser_session_for_run(None, &a));
        assert_ne!(first, browser_session_for_run(None, &b));
        assert_eq!(browser_session_for_run(Some("chatgpt-web"), &a), "chatgpt-web");
    }
    #[test] fn repair_budget_is_persisted_without_executing_tools_or_advancing_steps() {
        let dir = std::env::temp_dir().join(format!("cgu-repair-test-{}", random_id().unwrap()));
        fs::create_dir(&dir).unwrap();
        let lock = private_file(&dir.join("lock")).unwrap();
        // An older on-disk checkpoint deliberately has no repair_attempts key.
        let state: State = serde_json::from_value(serde_json::json!({
            "version":1, "cwd":dir, "profile":"", "browser_session":"test",
            "model":null,"effort":null,"project":"", "timeout_secs":120,
            "max_steps":10,"approve":true,"permission":"safe","phase":"ready",
            "conversation":"test", "anchor":"assistant-1", "reply":"broken reply",
            "step":4,"pending":null
        })).unwrap();
        let mut session = Session { dir: dir.clone(), state, _lock: lock };
        assert_eq!(session.repair_attempts(), 0);
        for expected in 1..=crate::protocol::MAX_TOOL_REPLY_REPAIRS {
            session.prepare_repair("invalid JSON").unwrap();
            assert_eq!(session.step(), 4);
            let persisted: State = serde_json::from_slice(&fs::read(dir.join("state.json")).unwrap()).unwrap();
            assert_eq!(persisted.repair_attempts, expected);
            assert_eq!(persisted.phase, Phase::Pending);
            assert!(persisted.pending.unwrap().text.contains("invalid JSON"));
            // Simulate receiving another completed but malformed reply.
            session.state.phase = Phase::Ready;
            session.state.pending = None;
            session.save().unwrap();
        }
        assert!(session.prepare_repair("invalid again").is_err());
        assert_eq!(session.phase(), Phase::Ready);
        session.begin_tools(5).unwrap();
        assert_eq!(session.repair_attempts(), 0);
        drop(session);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test] fn checkpoint_ids_cannot_escape_directory() { assert!(valid_id(&"a".repeat(32))); assert!(!valid_id("../state")); assert!(!valid_id(&"g".repeat(32))); }
}
