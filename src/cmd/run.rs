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

pub fn run(args: &RunArgs) -> Result<()> {
    let cwd: PathBuf = match &args.cwd {
        Some(dir) => PathBuf::from(dir),
        None => std::env::current_dir()?,
    };

    // Reuse ask's validation before connecting to or changing the browser.
    let images = super::ask::check_images(&args.images)?;
    let mut tool_specs = tools::builtin_specs();
    // Only native run advertises visual observations. Review/MCP remain unchanged.
    tool_specs.extend(visual_tools::specs());

    let opts = channel_opts_from_args(args);
    let mut channel = Channel::connect(&opts)?;
    if !images.is_empty() {
        eprintln!("[run] attaching {} image(s) to the initial task", images.len());
        channel.attach_images(images);
    }

    // Run the agent loop; the inner fn owns `channel` and always closes it.
    // auto_approve = !args.approve  (approve flag requests interactive confirmation)
    let result = agent_loop(
        &mut channel,
        &tool_specs,
        &args.task,
        args.max_steps,
        !args.approve,
        args.permission_mode,
        &cwd,
    );

    channel.close();
    // ChatGPT declared the task done — print the final answer to stdout.
    println!("{}", result?);
    Ok(())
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
    // even if the seed send fails. Text-only turns can use clipboard again.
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
    if matches!(protocol::parse_reply(&reply_text), Reply::Text(_)) {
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

    loop {
        match protocol::parse_reply(&reply_text) {
            Reply::Text(answer) => return Ok(answer),
            Reply::Tools(calls) => {
                step += 1;

                if step > max_steps {
                    eprintln!(
                        "[step {step}] max-steps limit ({max_steps}) reached without a final answer; stopping."
                    );
                    return Err(anyhow!("max-steps limit ({max_steps}) reached without a final answer"));
                }

                // Print concise progress to stderr; keep stdout for the final answer only.
                for call in &calls {
                    eprintln!("[step {step}] tool: {}", call.name);
                }

                let mut attachments = Vec::new();
                let results: Vec<_> = calls
                    .iter()
                    .map(|call| {
                        if tool_specs.iter().any(|t| t.name == call.name) {
                            if visual_tools::is_visual(&call.name) {
                                visual_tools::execute(call, cwd, auto_approve, &mut attachments)
                            } else {
                                tools::execute(call, cwd, auto_approve, permission_mode)
                            }
                        } else {
                            crate::protocol::ToolResult {
                                id: call.id.clone(),
                                ok: false,
                                content: format!("tool '{}' is not available here", call.name),
                            }
                        }
                    })
                    .collect();

                // Feed observations back to ChatGPT and get the next reply.
                let observation = protocol::render_results(&results);
                // Keep staged images alive until the logical send finishes. Clear
                // channel image state on both success and failure; text-only turns
                // resume the normal clipboard transport.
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
