//! Mode 2 · brain. ChatGPT drives local tools in an agent loop:
//!   1. seed the conversation with protocol::system_prompt(tools, task)
//!   2. channel.send → protocol::parse_reply
//!   3. if Tools: tools::execute each, protocol::render_results, send back; loop
//!   4. if Text: that's the final answer — print and stop
//! Respect --max-steps and --approve. Context accumulates inside ChatGPT, so
//! each turn only sends the new tool results, not the whole history.
//!
//! Owned by the MODES-1-2 agent.

use crate::channel::{Channel, ChannelOptions};
use crate::cli::RunArgs;
use crate::protocol::{self, Reply};
use crate::tools;
use anyhow::{anyhow, Result};
use std::path::PathBuf;

#[path = "visual_tools.rs"]
mod visual_tools;

#[path = "native_asset_tools.rs"]
mod native_asset_tools;

#[path = "run_session.rs"]
mod run_session;
use run_session::{Phase, Session};
use std::io::{self, IsTerminal, Write};

pub fn run(args: &RunArgs) -> Result<()> {
    let images = super::ask::check_images(&args.images)?;
    let mut specs = tools::builtin_specs();
    specs.extend(visual_tools::specs());
    let resume = args.resume_run.is_some();
    if !resume && args.task.trim().is_empty() && !args.interactive {
        anyhow::bail!("provide a task, --interactive, or --resume-run ID");
    }
    if !images.is_empty() && args.task.trim().is_empty() {
        anyhow::bail!("--image requires an initial task");
    }
    let mut session = if let Some(id) = &args.resume_run {
        let s = Session::load(id)?;
        if let Some(dir) = &args.cwd {
            if PathBuf::from(dir).canonicalize()?.as_path() != s.cwd() { anyhow::bail!("--cwd differs from saved workspace"); }
        }
        if !args.task.trim().is_empty() && s.phase() != Phase::Idle {
            anyhow::bail!("recover the pending task before starting a new one");
        }
        s
    } else {
        let cwd = match &args.cwd { Some(dir) => PathBuf::from(dir), None => std::env::current_dir()? }.canonicalize()?;
        if !cwd.is_dir() { anyhow::bail!("workspace is not a directory"); }
        Session::create(args, cwd)?
    };
    if native_asset_tools::available(session.permission()?) { specs.push(native_asset_tools::spec()); }
    let interactive = args.interactive || (resume && session.phase() == Phase::Idle && args.task.trim().is_empty());
    if interactive && !io::stdin().is_terminal() { anyhow::bail!("interactive run requires a terminal"); }
    eprintln!("[run] checkpoint: {} (workspace {})", session.id(), session.cwd().display());
    let opts = session.channel_options(channel_opts_from_args(args));
    eprintln!("[run] browser session: {}", session.browser_session());
    let mut channel = if resume {
        eprintln!("[run] resuming with saved workspace, permission and browser settings");
        Channel::attach(&opts, session.conversation().ok_or_else(|| anyhow!("no saved conversation"))?)?
    } else { Channel::connect(&opts)? };
    let result = (|| {
        channel.enable_native_images(session.checkpoint_dir())?;
        if resume { session.verify_recovery(&channel)?; }
        match session.phase() {
            Phase::Ready => drive_saved(&mut channel, &specs, &mut session)?,
            Phase::Pending | Phase::NotSent => {
                session.send_pending(&mut channel)?;
                drive_saved(&mut channel, &specs, &mut session)?;
            }
            Phase::New | Phase::Idle => {
                if !args.task.trim().is_empty() {
                    start_task(&mut channel, &specs, &mut session, &args.task, &images)?;
                }
            }
            _ => anyhow::bail!("unsafe recovery phase"),
        }
        if interactive {
            eprintln!("[run] interactive mode: /exit, /status, /help. Enter sends a task.");
            loop {
                eprint!("\ncgu> "); io::stderr().flush()?;
                let mut line = String::new();
                if io::stdin().read_line(&mut line)? == 0 { break; }
                let task = line.trim();
                match task {
                    "" => continue,
                    "/exit" | "/quit" => break,
                    "/help" => { eprintln!("Type a follow-up task. /status shows the session id. /exit ends the session."); continue; }
                    "/status" => { eprintln!("[run] checkpoint {} · browser session {} · conversation {:?} · workspace {}", session.id(), session.browser_session(), session.conversation(), session.cwd().display()); continue; }
                    _ => start_task(&mut channel, &specs, &mut session, task, &[])?,
                }
            }
        }
        Ok(())
    })();
    channel.close();
    if result.is_err() {
        eprintln!("[run] saved checkpoint {} (phase {:?}); use --resume-run only if the checkpoint proves recovery safe", session.id(), session.phase());
    }
    result
}

fn start_task(channel: &mut Channel, specs: &[crate::protocol::ToolSpec], session: &mut Session, task: &str, images: &[String]) -> Result<()> {
    let mut text = if session.phase() == Phase::New {
        protocol::system_prompt(specs, task)
    } else {
        // A follow-up stays in the same conversation and uses the existing tool protocol.
        // Plain answers are valid; no forced connection-check tool call.
        format!("New user request (same workspace and tool protocol):\n\n{task}")
    };
    text.push_str("\n\nImage workflow: when the user requests a new or edited image asset, you may use ChatGPT's native image generation as its own response (no local-tool JSON in that response). The controller will collect the new image bytes and send an asset receipt. Wait for that receipt before trying to use an image on disk. If save_generated_image is available, use it with the receipt id and an appropriate unused workspace path, then continue the original coding task. For ordinary tasks keep using the normal tool protocol. Never regenerate just because the controller acknowledges the image.");
    if !images.is_empty() { eprintln!("[run] attaching {} image(s) to the initial task", images.len()); }
    session.prepare(text, images, true)?;
    session.send_pending(channel)?;
    drive_saved(channel, specs, session)
}

fn drive_saved(channel: &mut Channel, specs: &[crate::protocol::ToolSpec], session: &mut Session) -> Result<()> {
    loop {
        if !session.image_notice().is_empty() {
            let step=session.step().saturating_add(1);
            if step>session.max_steps() {anyhow::bail!("image files saved, but max-steps reached before continuation");}
            let files: Vec<_>=session.image_notice().iter().map(|asset|serde_json::json!({
                "id":asset.id,"filename":asset.filename,"bytes":asset.bytes,"format":asset.format,
                "width":asset.width,"height":asset.height,"sha256":asset.sha256,
                "local_path":session.checkpoint_dir().join("generated").join(&asset.filename)
            })).collect();
            let receipt=serde_json::to_string_pretty(&files)?;
            let instructions=if native_asset_tools::available(session.permission()?) {
                "If the original user task needs a project file, use save_generated_image with the exact id and a suitable unused workspace-relative path; then integrate and verify it. If no project change is requested, report the completed image and its saved path. Do not generate again unless the user specifically asked for another image."
            } else {
                "The image files are stored in the private checkpoint; this mode cannot install them into the workspace. Report the result and do not try to bypass that restriction or regenerate."
            };
            let message=format!("Controller result (not a new user request): the native image turn completed and these image files were saved and SHA-256 verified.\n{receipt}\n{instructions}\nContinue the original task using the existing tool protocol. Return a plain final answer only when the original task is complete.");
            session.begin_tools(step)?;
            session.prepare(message,&[],false)?;
            session.send_pending(channel)?;
            continue;
        }
        let parsed = protocol::parse_agent_reply(session.reply());
        let reply = match parsed {
            Ok(Reply::Text(_)) if session.repair_attempts() > 0 => {
                Err("repair reply did not contain a complete tool-call envelope".to_owned())
            }
            other => other,
        };
        let reply = match reply {
            Ok(reply) => reply,
            Err(reason) => {
                session.prepare_repair(&reason)?;
                eprintln!("[repair {}/{}] {}; asking for corrected JSON (no tools executed)",
                    session.repair_attempts(), protocol::MAX_TOOL_REPLY_REPAIRS, reason);
                session.send_pending(channel)?;
                continue;
            }
        };
        match reply {
            Reply::Text(answer) => {
                session.finish()?;
                println!("{answer}");
                return Ok(());
            }
            Reply::Tools(calls) => {
                let step = session.step().saturating_add(1);
                if step > session.max_steps() { anyhow::bail!("max-steps limit reached; no further tools executed"); }
                session.begin_tools(step)?;
                let mut attachments = Vec::new();
                let results = execute_round(&calls, specs, session.cwd(), session.auto_approve(), session.permission()?, step, &mut attachments, Some(session));
                let paths: Vec<String> = attachments.iter().map(|a| a.upload_path()).collect();
                session.prepare(protocol::render_results(&results), &paths, false)?;
                if !paths.is_empty() { eprintln!("[step {step}] attaching {} visual observation(s)", paths.len()); }
                session.send_pending(channel).map_err(|e| anyhow!("channel send error at step {step}: {e:#}"))?;
            }
        }
    }
}

fn execute_round(calls: &[crate::protocol::ToolCall], specs: &[crate::protocol::ToolSpec], cwd: &std::path::Path, auto_approve: bool, permission: crate::cli::PermissionMode, step: u32, attachments: &mut Vec<visual_tools::Attachment>, session: Option<&Session>) -> Vec<crate::protocol::ToolResult> {
    for call in calls { eprintln!("[step {step}] tool: {}", call.name); }
    calls.iter().map(|call| {
        if specs.iter().any(|t| t.name == call.name) {
            if visual_tools::is_visual(&call.name) { visual_tools::execute(call, cwd, auto_approve, attachments) }
            else if call.name=="save_generated_image" {
                match session {Some(s)=>native_asset_tools::execute(call,s),None=>crate::protocol::ToolResult{id:call.id.clone(),ok:false,content:"native image store is not available in this mode".into()}}
            } else { tools::execute(call, cwd, auto_approve, permission) }
        } else { crate::protocol::ToolResult { id: call.id.clone(), ok: false, content: format!("tool '{}' is not available here", call.name) } }
    }).collect()
}

/// Core agent loop. Seeded with the system prompt, then drives tool calls until
/// ChatGPT returns a plain-text final answer (returned) or max_steps is
/// exhausted. Only tools in `tool_specs` run: a call to any other is answered
/// with an error, so a caller that offers a subset (`review`) gets just that.
pub(crate) fn agent_loop(
    channel: &mut Channel,
    tool_specs: &[crate::protocol::ToolSpec],
    task: &str,
    max_steps: u32,
    auto_approve: bool,
    permission_mode: crate::cli::PermissionMode,
    cwd: &std::path::Path,
) -> Result<String> {
    // Seed the conversation: the system prompt teaches ChatGPT the tool protocol.
    let seed = protocol::system_prompt(tool_specs, task);
    // The channel retains images for the initial logical send, including its
    // existing retry handling. Clear them before priming or any tool result,
    // even if the seed send fails. Text-only turns can use virtual paste again.
    let first_reply = channel.send(&seed);
    channel.attach_images(Vec::new());
    let mut reply_text = first_reply?;

    // Fallback priming. This used to fire on essentially every run, and the
    // diagnosis was "grounded web models refuse to *invent* a tool call on turn
    // 1". That was a misread. The real cause was upstream: a typed newline is a
    // SUBMIT in the composer, so this multi-line system prompt was shredded into
    // one chat message per line and the model never saw the protocol intact —
    // and separately, the reply parser only matched a literal ```json fence,
    // which rendered innerText can never contain, so any tool call it *did*
    // emit was misread as a final answer. Both are fixed (see channel.rs's
    // js_insert_text and protocol::parse_reply), and turn 1 now normally calls a
    // tool on its own. Keep the nudge as a genuine fallback for the occasional
    // model that still opens with prose. One shot.
    if matches!(protocol::parse_agent_reply(&reply_text), Ok(Reply::Text(_))) {
        eprintln!("[prime] no tool call on turn 1 — sending a connection-check nudge");
        // Single-line, NO code fence: a fenced ```json block gets mangled by the
        // composer's markdown handling (the model reported "the block was not
        // included"). The parser scans for a bare balanced {...} anywhere in the
        // reply, so a one-liner is the robust shape to ask for.
        let nudge = "You did not emit a tool call. This is NOT a chat — a controller \
            program on the user's machine executes your tool calls for real and returns the \
            results. As a one-time connection check, reply with EXACTLY this single line and \
            nothing else (no code fence, no commentary): \
            {\"tool_calls\":[{\"id\":\"call_0\",\"name\":\"list_dir\",\"input\":{\"path\":\".\"}}]}  \
            After you receive its result, keep going on the original task by replying with the \
            same single-line JSON shape for each tool call.";
        reply_text = channel.send(nudge)?;
    }

    let mut step: u32 = 0;
    let mut repairs: u8 = 0;

    loop {
        let parsed = protocol::parse_agent_reply(&reply_text);
        let reply = match parsed {
            Ok(Reply::Text(_)) if repairs > 0 => Err("repair reply did not contain a complete tool-call envelope".to_owned()),
            other => other,
        };
        let reply = match reply {
            Ok(reply) => reply,
            Err(reason) => {
                if repairs >= protocol::MAX_TOOL_REPLY_REPAIRS {
                    anyhow::bail!("tool-call JSON is still invalid after {repairs} repair attempts; no tools from the rejected reply were executed");
                }
                repairs += 1;
                eprintln!("[repair {repairs}/{}] {reason}; asking for corrected JSON (no tools executed)", protocol::MAX_TOOL_REPLY_REPAIRS);
                reply_text = channel.send(&protocol::tool_reply_repair_prompt(&reason))?;
                continue;
            }
        };
        match reply {
            Reply::Text(answer) => return Ok(answer),
            Reply::Tools(calls) => {
                repairs = 0;
                step += 1;

                if step > max_steps {
                    eprintln!(
                        "[step {step}] max-steps limit ({max_steps}) reached without a final answer; stopping."
                    );
                    return Err(anyhow!("max-steps limit ({max_steps}) reached without a final answer"));
                }

                let mut attachments = Vec::new();
                let results = execute_round(&calls, tool_specs, cwd, auto_approve, permission_mode, step, &mut attachments, None);

                // Feed observations back to ChatGPT and get the next reply.
                let observation = protocol::render_results(&results);
                // Keep staged images alive until the logical send finishes. Clear
                // channel image state on both success and failure; text-only turns
                // resume the normal virtual-paste transport.
                if !attachments.is_empty() {
                    eprintln!("[step {step}] attaching {} visual observation(s)", attachments.len());
                    channel.attach_images(attachments.iter().map(|a| a.upload_path()).collect());
                }
                let sent = channel.send(&observation);
                channel.attach_images(Vec::new());
                reply_text = sent.map_err(|e| anyhow!("channel send error at step {step}: {e:#}"))?;
            }
        }
    }
}

/// Map the flattened ChannelArgs onto the engine's ChannelOptions.
fn channel_opts_from_args(args: &RunArgs) -> ChannelOptions {
    ChannelOptions {
        profile: args.channel.profile.clone(),
        session: args.channel.session.clone(),
        project: args.channel.project.clone(),
        timeout_secs: args.channel.timeout,
        model: args.channel.model.clone(),
        effort: args.channel.effort.clone(),
        busy_fail: args.channel.busy == crate::cli::BusyPolicy::Fail,
        receipt: None,
        ignore_cooldown: false,
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;

    fn parse_run(argv: &[&str]) -> RunArgs {
        match Cli::try_parse_from(argv.iter().copied()).unwrap().command {
            Command::Run(args) => args,
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn interactive_run_can_omit_initial_task() {
        let args = parse_run(&["chatgpt-use", "run", "--interactive"]);
        assert!(args.interactive);
        assert!(args.task.is_empty());
    }

    #[test]
    fn resume_run_can_omit_task() {
        let args = parse_run(&["chatgpt-use", "run", "--resume-run", "a"]);
        assert_eq!(args.resume_run.as_deref(), Some("a"));
        assert!(args.task.is_empty());
    }

    #[test]
    fn run_without_images_is_unchanged() {
        let args = parse_run(&["chatgpt-use", "run", "inspect project"]);
        assert!(args.images.is_empty());
        assert_eq!(args.task, "inspect project");
    }

    #[test]
    fn run_accepts_multiple_images_and_existing_options() {
        let args = parse_run(&[
            "chatgpt-use", "run", "--model", "high", "--approve", "--image",
            "before.png", "--image", "after.webp", "fix layout",
        ]);
        assert_eq!(args.images, vec!["before.png".to_string(), "after.webp".to_string()]);
        assert_eq!(args.task, "fix layout");
        assert_eq!(args.channel.model.as_deref(), Some("high"));
        assert!(args.approve);
    }

    #[test]
    fn run_accepts_family_and_effort_together() {
        let args = parse_run(&["chatgpt-use", "run", "--model", "GPT-6.2", "--effort", "high", "inspect project"]);
        assert_eq!(args.channel.model.as_deref(), Some("GPT-6.2"));
        assert_eq!(args.channel.effort.as_deref(), Some("high"));
        let opts = channel_opts_from_args(&args);
        assert_eq!(opts.effort.as_deref(), Some("high"));
    }

    #[test]
    fn invalid_image_is_rejected_before_browser_connection() {
        let args = parse_run(&[
            "chatgpt-use", "run", "--image", "not-an-image.txt", "inspect project",
        ]);
        assert!(run(&args).unwrap_err().to_string().contains("not a supported image"));
    }

    #[test]
    fn too_many_images_are_rejected_before_browser_connection() {
        let mut args = parse_run(&["chatgpt-use", "run", "inspect project"]);
        args.images = vec!["shot.png".to_string(); 11];
        assert!(run(&args).unwrap_err().to_string().contains("at most 10 images"));
    }
}
