//! Native image results for `run`: capture only a newly submitted turn's
//! rendered generated-image assets. No canvas screenshots, clipboard, new
//! conversation, external worker, or automatic re-generation on failure.
use super::{ab_eval, Channel, UserTurns};
use anyhow::{anyhow, bail, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, io::{Read, Write}, path::{Path, PathBuf}};

const MAX_BYTES: usize = 32 * 1024 * 1024;
const CHUNK: usize = 192 * 1024;
const MAX_IMAGES: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct GeneratedAsset {
    pub(crate) id: String,
    pub(crate) filename: String,
    pub(crate) bytes: usize,
    pub(crate) format: String,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Preview { key: String, width: u32, height: u32 }
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct ImageState { user_id: Option<String>, cards: usize, pending: usize, assets: Vec<Preview> }

#[derive(Default)]
pub(super) struct Watch {
    user: Option<String>,
    seen: bool,
    label_pending: bool,
    previous: Option<Vec<Preview>>,
    stable: usize,
}

pub(super) enum Poll { Text, Wait, Ready }

fn label_only(text: &str) -> bool {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).flat_map(char::to_lowercase).collect();
    matches!(compact.as_str(), "chatgptsaid:" | "chatgptsaid:chatgpt")
}

impl Watch {
    pub(super) fn observe(&mut self, state: &Value, base: &UserTurns, generating: bool, text: &str) -> Result<Poll> {
        let current: ImageState = serde_json::from_value(state.get("image_reply").cloned().unwrap_or(Value::Null))
            .context("cannot read native image reply state")?;
        let is_new = current.user_id.as_ref().is_some_and(|id| !base.ids.contains(id) && !base.known.contains(id));
        if let Some(id) = &current.user_id {
            if is_new {
                if self.user.as_ref().is_some_and(|u| u != id) { bail!("latest user turn changed during the run; refusing to collect images"); }
                self.user = Some(id.clone());
            }
        }
        // Old cards can still be mounted while the newly submitted message
        // renders. They must not wedge an otherwise ordinary text turn.
        // The assistant heading can also appear briefly during ordinary text
        // generation. Wait for content, but only latch an actual image card.
        self.label_pending = label_only(text);
        if (is_new || current.user_id.is_none()) && current.cards > 0 {
            self.seen = true;
        }
        if !self.seen { return Ok(if self.label_pending { Poll::Wait } else { Poll::Text }); }
        if !is_new || current.user_id != self.user || generating || current.cards == 0 || current.pending != 0 || current.assets.is_empty() {
            self.previous = None;
            self.stable = 0;
            return Ok(Poll::Wait);
        }
        if current.assets.len() > MAX_IMAGES { bail!("more than {MAX_IMAGES} rendered images in the latest turn; inspect the browser"); }
        if self.previous.as_ref() == Some(&current.assets) { self.stable += 1; }
        else { self.previous = Some(current.assets); self.stable = 1; }
        Ok(if self.stable >= 2 { Poll::Ready } else { Poll::Wait })
    }
    pub(super) fn has_image_hint(&self) -> bool { self.seen || self.label_pending }
    pub(super) fn reset_stability(&mut self) { self.previous = None; self.stable = 0; }
}

fn digest(data: &[u8]) -> String { format!("{:x}", Sha256::digest(data)) }
fn format(data: &[u8]) -> Result<&'static str> {
    if data.len() >= 45 && data.starts_with(b"\x89PNG\r\n\x1a\n") && data.get(12..16)==Some(&b"IHDR"[..]) && data.ends_with(b"IEND\xae\x42\x60\x82") { return Ok("png"); }
    if data.len() >= 4 && data.starts_with(b"\xff\xd8\xff") && data.ends_with(b"\xff\xd9") { return Ok("jpg"); }
    if data.len() >= 20 && data.starts_with(b"RIFF") && data.get(8..12)==Some(&b"WEBP"[..]) {
        let declared = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        if declared.checked_add(8)==Some(data.len()) { return Ok("webp"); }
    }
    bail!("image source did not return a recognized complete PNG, JPEG or WebP container")
}
fn token() -> Result<String> {
    let mut random=[0u8;16];
    getrandom::fill(&mut random).map_err(|e| anyhow!("image capture entropy: {e}"))?;
    Ok(random.iter().map(|b|format!("{b:02x}")).collect::<Vec<_>>().join(""))
}

pub(crate) fn asset_dir(run: &Path) -> Result<PathBuf> {
    let dir = run.join("generated");
    let mut builder=fs::DirBuilder::new();
    #[cfg(unix)] { use std::os::unix::fs::DirBuilderExt; builder.mode(0o700); }
    match builder.create(&dir) { Ok(())=>{}, Err(e) if e.kind()==std::io::ErrorKind::AlreadyExists=>{}, Err(e)=>return Err(e.into()) }
    if !fs::symlink_metadata(&dir)?.file_type().is_dir() || dir.canonicalize()? != dir { bail!("unsafe generated image directory"); }
    Ok(dir)
}

fn store(dir: &Path, data: &[u8], preview: &Preview) -> Result<GeneratedAsset> {
    if data.is_empty() || data.len()>MAX_BYTES { bail!("invalid image size"); }
    let kind=format(data)?;
    let sha256=digest(data);
    let filename=format!("{sha256}.{kind}");
    let path=dir.join(&filename);
    let tmp=dir.join(format!("capture-{}.tmp",token()?));
    let mut opts=fs::OpenOptions::new(); opts.write(true).create_new(true);
    #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; opts.mode(0o600); }
    let result=(||->Result<()> {
        let mut f=opts.open(&tmp)?;
        f.write_all(data)?; f.sync_all()?; drop(f);
        match fs::hard_link(&tmp,&path) {
            Ok(())=>{},
            Err(e) if e.kind()==std::io::ErrorKind::AlreadyExists=>{
                let m=fs::symlink_metadata(&path)?;
                if !m.file_type().is_file() || m.len()!=data.len() as u64 { bail!("existing generated asset differs"); }
                let mut existing=Vec::new(); fs::File::open(&path)?.take((MAX_BYTES+1) as u64).read_to_end(&mut existing)?;
                if existing!=data { bail!("existing generated asset hash collision or corruption"); }
            },
            Err(e)=>return Err(e.into()),
        }
        #[cfg(unix)] fs::File::open(dir)?.sync_all()?;
        Ok(())
    })();
    let _=fs::remove_file(&tmp);
    result?;
    Ok(GeneratedAsset{id:sha256.clone(),filename,bytes:data.len(),format:kind.into(),width:preview.width,height:preview.height,sha256})
}

// Read from the current page in small bounded chunks. No base64 in argv, and
// no asset URL in the terminal or checkpoint. Revalidate the whole gallery
// before reading each distinct source. Keep byte identity with the page hash.
fn fetch(channel: &Channel, watch: &Watch, index: usize, budget: f64) -> Result<Vec<u8>> {
    let user=watch.user.as_ref().ok_or_else(||anyhow!("no verified user turn"))?;
    let previews=watch.previous.as_ref().ok_or_else(||anyhow!("no stable images"))?;
    let cid=channel.convo_id.as_ref().ok_or_else(||anyhow!("no pinned conversation for image capture"))?;
    let token=token()?;
    let req=json!({"conversation":cid,"user":user,"assets":previews,"index":index,"maxBytes":MAX_BYTES,"token":token});
    let js=super::js_native_fetch(&req);
    let deadline=std::time::Instant::now()+std::time::Duration::from_secs_f64(budget.max(2.0));
    let result=(||->Result<Vec<u8>> {
        let res=ab_eval(&channel.ab,&js,&channel.session,budget).map_err(|_|anyhow!("could not read generated image from the pinned browser tab"))?;
        if res.get("ok").and_then(Value::as_bool)!=Some(true) { bail!("generated image fetch failed: {}",res.get("error").and_then(Value::as_str).unwrap_or("unknown browser error")); }
        let size=res.get("bytes").and_then(Value::as_u64).filter(|n|*n>0 && *n<=MAX_BYTES as u64).ok_or_else(||anyhow!("invalid image byte count"))? as usize;
        let hash=res.get("sha256").and_then(Value::as_str).ok_or_else(||anyhow!("missing browser image hash"))?;
        let mut out=Vec::with_capacity(size);
        while out.len()<size {
            if super::cancel_requested() { bail!("cancelled during image download; no automatic regeneration"); }
            if std::time::Instant::now() >= deadline {bail!("image download exceeded the remaining turn budget; inspect the original conversation");}
            let start=out.len(); let end=(start+CHUNK).min(size);
            let req=json!({"token":token,"conversation":cid,"user":user,"start":start,"end":end});
            let js=format!("(() => {{const r={req};\n{}\n}})()", include_str!("native_image_read.js"));
            let v=ab_eval(&channel.ab,&js,&channel.session,budget).map_err(|_|anyhow!("image chunk transfer failed"))?;
            if v.get("ok").and_then(Value::as_bool)!=Some(true) || v.get("offset").and_then(Value::as_u64)!=Some(start as u64) { bail!("image cache or conversation changed during download"); }
            let b64=v.get("b64").and_then(Value::as_str).ok_or_else(||anyhow!("missing image chunk"))?;
            let bytes=STANDARD.decode(b64).context("decoding image chunk")?;
            if bytes.len()!=end-start { bail!("truncated or oversized image chunk"); }
            out.extend(bytes);
        }
        if digest(&out)!=hash { bail!("image SHA-256 mismatch"); }
        Ok(out)
    })();
    let clear=format!("(() => {{if(globalThis.__cguNativeAsset?.token==={}) delete globalThis.__cguNativeAsset;return JSON.stringify(true);}})()",json!(token));
    let _=ab_eval(&channel.ab,&clear,&channel.session,budget);
    result
}

pub(super) fn collect(channel:&Channel, watch:&Watch, dir:&Path, budget:f64) -> Result<Vec<GeneratedAsset>> {
    let previews=watch.previous.as_ref().ok_or_else(||anyhow!("missing stable image previews"))?;
    let mut assets=Vec::new();
    let start=std::time::Instant::now();
    for (index,preview) in previews.iter().enumerate() {
        let remaining=budget-start.elapsed().as_secs_f64();
        if remaining<2.0 {bail!("image collection exceeded the turn budget; already saved files are retained");}
        let data=fetch(channel,watch,index,remaining)?;
        let saved=store(dir,&data,preview)?;
        eprintln!("[image] saved {} bytes to {}",saved.bytes,dir.join(&saved.filename).display());
        if !assets.iter().any(|a:&GeneratedAsset|a.id==saved.id) {assets.push(saved);}
    }
    if assets.is_empty() { bail!("image turn yielded no saved files"); }
    Ok(assets)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(user:&str, cards:usize, pending:usize) -> Value {json!({"image_reply":{"user_id":user,"cards":cards,"pending":pending,"assets":[{"key":"one","width":1024,"height":1024}]}})}
    #[test] fn image_requires_new_user_and_two_idle_reads() {
        let base=UserTurns{count:1,ids:vec!["old".into()],known:vec!["old".into()]};
        let mut w=Watch::default();
        assert!(matches!(w.observe(&sample("old",1,0),&base,false,"old answer").unwrap(),Poll::Text));
        assert!(matches!(w.observe(&sample("old",1,0),&base,false,"ChatGPT said:ChatGPT").unwrap(),Poll::Wait));
        assert!(matches!(w.observe(&sample("new",1,1),&base,false,"").unwrap(),Poll::Wait));
        assert!(matches!(w.observe(&sample("new",1,0),&base,true,"").unwrap(),Poll::Wait));
        assert!(matches!(w.observe(&sample("new",1,0),&base,false,"").unwrap(),Poll::Wait));
        assert!(matches!(w.observe(&sample("new",1,0),&base,false,"").unwrap(),Poll::Ready));
        assert!(w.observe(&sample("other",1,0),&base,false,"").is_err());
    }
    #[test] fn text_and_ui_label_are_distinct() {
        let mut w=Watch::default();let b=UserTurns::default();
        assert!(matches!(w.observe(&sample("new",0,0),&b,false,"answer").unwrap(),Poll::Text));
        assert!(matches!(w.observe(&sample("new",0,0),&b,false,"ChatGPT said:\nChatGPT").unwrap(),Poll::Wait));
        assert!(matches!(w.observe(&sample("new",0,0),&b,false,"ordinary final text").unwrap(),Poll::Text));
        assert!(!w.has_image_hint());
    }
    #[test] fn invalid_images_rejected() {assert!(format(b"<html>").is_err());assert!(format(b"\x89PNG\r\n\x1a\n").is_err());}
}
