use crate::service::exec::exec_handle::{ExecHandle, ExitStatus};
use boxlite_shared::ExecOutput;
use std::os::unix::io::AsRawFd;
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex};
use tokio::task::JoinHandle;
use tonic::Status;
use tracing::info;

/// Abstraction for checking container init health.
///
/// Decouples ExecutionState (state layer) from the Container type (container module),
/// following Dependency Inversion: the exec module defines the interface it needs,
/// and the container module implements it.
pub(crate) trait InitHealthCheck: Send + Sync {
    /// Check if the init process is still running.
    fn is_running(&self) -> bool;

    /// Diagnose why init exited. Includes status, PID, init stdout/stderr.
    /// May only return full output once (drains init pipes).
    fn diagnose_exit(&mut self) -> String;
}

/// Inner state that requires synchronization.
struct Inner {
    /// The process handle (owns pid, pty_controller, stdin, stdout, stderr)
    handle: Option<ExecHandle>,
    /// Stdout/stderr forwarding tasks (set on attach)
    output_tasks: Vec<JoinHandle<()>>,
    /// Set once the execution timeout watcher has signaled this process.
    timed_out: bool,
    /// Cached process exit status once a waiter or timeout watcher has reaped it.
    exit_status: Option<ExitStatus>,
    /// Optional init health checker for the container this exec runs in.
    /// Used to detect container init death when exec gets SIGKILL.
    init_health: Option<Arc<Mutex<dyn InitHealthCheck>>>,
}

/// Execution state.
///
/// Handle owns pid, pty_controller, stdin, stdout, stderr.
/// stdin is taken on send_input(), stdout/stderr are taken on attach().
#[derive(Clone)]
pub(crate) struct ExecutionState {
    inner: Arc<Mutex<Inner>>,
}

impl ExecutionState {
    /// Create new execution state.
    pub(super) fn new(handle: ExecHandle) -> Self {
        let inner = Inner {
            handle: Some(handle),
            output_tasks: Vec::new(),
            timed_out: false,
            exit_status: None,
            init_health: None,
        };

        Self {
            inner: Arc::new(Mutex::new(inner)),
        }
    }

    /// Create execution state with an init health checker.
    ///
    /// Enables detection of container init death when the exec'd process
    /// receives SIGKILL (PID namespace teardown).
    pub(super) fn new_with_init_health(
        handle: ExecHandle,
        init_health: Arc<Mutex<dyn InitHealthCheck>>,
    ) -> Self {
        let inner = Inner {
            handle: Some(handle),
            output_tasks: Vec::new(),
            timed_out: false,
            exit_status: None,
            init_health: Some(init_health),
        };

        Self {
            inner: Arc::new(Mutex::new(inner)),
        }
    }

    /// Check if the container init process died.
    ///
    /// Returns `Some(diagnosis)` if init is dead, `None` if alive or no health checker.
    pub(super) async fn check_container_death(&self) -> Option<String> {
        let inner = self.inner.lock().await;
        let health = inner.init_health.as_ref()?;
        let mut health = health.lock().await;
        if health.is_running() {
            return None;
        }
        Some(health.diagnose_exit())
    }

    /// Get PID for execution.
    #[allow(dead_code)] // API completeness
    pub async fn get_pid(&self) -> Option<u32> {
        let inner = self.inner.lock().await;
        inner.handle.as_ref().map(|h| h.pid().as_raw() as u32)
    }

    /// Send input to execution stdin.
    ///
    /// Takes stdin from handle, spawns forwarding task, returns task handle.
    /// Note: First message has already been read to extract execution_id.
    pub async fn send_input(
        &self,
        first: boxlite_shared::ExecStdin,
        mut stream: tonic::Streaming<boxlite_shared::ExecStdin>,
    ) -> Result<JoinHandle<Result<(), Status>>, Status> {
        // Take stdin from handle
        let mut stdin = {
            let mut inner = self.inner.lock().await;
            let handle = inner
                .handle
                .as_mut()
                .ok_or_else(|| Status::failed_precondition("Handle not available"))?;

            handle
                .stdin()
                .ok_or_else(|| Status::already_exists("Stdin already taken"))?
        };

        // Spawn forwarding task
        let task = tokio::spawn(async move {
            // Write first message data
            if !first.data.is_empty() {
                stdin
                    .write_all(&first.data)
                    .await
                    .map_err(|e| Status::internal(format!("Stdin write failed: {}", e)))?;
            }
            if first.close {
                return Ok(());
            }

            // Forward remaining messages
            while let Some(msg) = stream.message().await? {
                if !msg.data.is_empty() {
                    stdin
                        .write_all(&msg.data)
                        .await
                        .map_err(|e| Status::internal(format!("Stdin write failed: {}", e)))?;
                }
                if msg.close {
                    break;
                }
            }
            Ok(())
        });

        Ok(task)
    }

    /// Wait for process to exit.
    ///
    /// Routes to the correct wait mechanism based on executor type:
    /// - Container processes (init_health.is_some()) → zygote IPC polling
    /// - Guest processes (init_health.is_none()) → direct waitpid
    pub async fn wait_process(&self) -> Result<ExitStatus, Status> {
        let (pid, is_container) = {
            let inner = self.inner.lock().await;
            if let Some(status) = inner.exit_status {
                return Ok(status);
            }
            let pid = inner
                .handle
                .as_ref()
                .ok_or_else(|| Status::failed_precondition("Handle not available"))?
                .pid();
            (pid, inner.init_health.is_some())
        };

        let status_result = if is_container {
            Self::wait_via_zygote(pid).await
        } else {
            Self::wait_direct(pid).await
        };

        let status = match status_result {
            Ok(status) => status,
            Err(err) => {
                let inner = self.inner.lock().await;
                if let Some(status) = inner.exit_status {
                    return Ok(status);
                }
                return Err(err);
            }
        };

        let mut inner = self.inner.lock().await;
        inner.exit_status.get_or_insert(status);
        Ok(status)
    }

    pub async fn was_timed_out(&self) -> bool {
        let inner = self.inner.lock().await;
        inner.timed_out
    }

    /// Wait for a container process via zygote WNOHANG polling.
    ///
    /// Container processes are children of the zygote (created by clone3).
    /// Uses WNOHANG to avoid holding the zygote Mutex for the process lifetime.
    /// Retries every 10ms until the process exits.
    async fn wait_via_zygote(pid: nix::unistd::Pid) -> Result<ExitStatus, Status> {
        use crate::container::zygote;
        use crate::service::exec::exec_handle::ExitStatus;

        loop {
            let result = tokio::task::spawn_blocking(move || {
                zygote::ZYGOTE.get().expect("zygote not started").wait(pid)
            })
            .await
            .map_err(|e| Status::internal(format!("spawn_blocking failed: {e}")))?
            .map_err(|e| Status::internal(format!("zygote wait failed: {e}")))?;

            match result {
                zygote::WaitResult::StillAlive => {
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    continue;
                }
                zygote::WaitResult::Exited { code } => return Ok(ExitStatus::Code(code)),
                zygote::WaitResult::Signaled { signal } => {
                    return Ok(ExitStatus::Signal(
                        nix::sys::signal::Signal::try_from(signal)
                            .unwrap_or(nix::sys::signal::Signal::SIGKILL),
                    ))
                }
                zygote::WaitResult::Failed { error } => {
                    return Err(Status::internal(format!("wait failed: {error}")))
                }
            }
        }
    }

    /// Wait for a guest process via direct waitpid.
    ///
    /// Guest processes are spawned by std::process::Command and are direct
    /// children of this process. Blocking waitpid is fine here since it
    /// doesn't hold any shared mutex.
    async fn wait_direct(pid: nix::unistd::Pid) -> Result<ExitStatus, Status> {
        use nix::sys::wait::{waitpid, WaitStatus};

        #[allow(clippy::result_large_err)] // Status is the standard error type in this module
        tokio::task::spawn_blocking(move || match waitpid(pid, None) {
            Ok(WaitStatus::Exited(_, code)) => Ok(ExitStatus::Code(code)),
            Ok(WaitStatus::Signaled(_, signal, _)) => Ok(ExitStatus::Signal(signal)),
            Ok(other) => Err(Status::internal(format!(
                "unexpected wait status: {other:?}"
            ))),
            Err(e) => Err(Status::internal(format!("waitpid({pid}) failed: {e}"))),
        })
        .await
        .map_err(|e| Status::internal(format!("spawn_blocking failed: {e}")))?
    }

    /// Attach to execution output.
    ///
    /// Takes stdout/stderr from handle and starts forwarding tasks.
    /// Returns stream of output chunks.
    pub async fn attach(
        &self,
        exec_id: &str,
    ) -> Result<mpsc::Receiver<Result<ExecOutput, Status>>, Status> {
        use boxlite_shared::{exec_output, Stderr, Stdout};
        use futures::StreamExt;

        let (tx, rx) = mpsc::channel(100);

        // Take stdout/stderr from handle
        let (stdout, stderr) = {
            let mut inner = self.inner.lock().await;

            if !inner.output_tasks.is_empty() {
                return Err(Status::already_exists("Already attached"));
            }

            let handle = inner
                .handle
                .as_mut()
                .ok_or_else(|| Status::failed_precondition("Handle not available"))?;

            let stdout = handle.stdout();
            let stderr = handle.stderr();

            (stdout, stderr)
        };

        // Spawn forwarding tasks
        let mut tasks = Vec::new();

        // Spawn stdout forwarding task
        let exec_id_string = exec_id.to_string();
        if let Some(mut stdout) = stdout {
            let tx = tx.clone();
            let handle = tokio::spawn(async move {
                while let Some(chunk) = stdout.next().await {
                    let msg = ExecOutput {
                        event: Some(exec_output::Event::Stdout(Stdout { data: chunk })),
                    };
                    if tx.send(Ok(msg)).await.is_err() {
                        break;
                    }
                }
                info!(execution = ?exec_id_string, "Stdout forwarding task ended");
            });
            tasks.push(handle);
        }

        // Spawn stderr forwarding task
        let exec_id_string = exec_id.to_string();
        if let Some(mut stderr) = stderr {
            let tx = tx.clone();
            let handle = tokio::spawn(async move {
                while let Some(chunk) = stderr.next().await {
                    let msg = ExecOutput {
                        event: Some(exec_output::Event::Stderr(Stderr { data: chunk })),
                    };
                    if tx.send(Ok(msg)).await.is_err() {
                        break;
                    }
                }
                info!(execution = ?exec_id_string, "Stderr forwarding task ended");
            });
            tasks.push(handle);
        }

        // Store tasks
        {
            let mut inner = self.inner.lock().await;
            inner.output_tasks = tasks;
        }

        Ok(rx)
    }

    /// Kill process with signal.
    ///
    /// Returns true if signal was sent, false if already exited.
    pub async fn kill(&self, signal: nix::sys::signal::Signal) -> bool {
        let inner = self.inner.lock().await;

        if let Some(ref handle) = inner.handle {
            handle.kill(signal).is_ok()
        } else {
            false
        }
    }

    /// Kill process for timeout handling and record the timeout under the
    /// same lock so wait cannot observe a signal-caused exit as completed.
    pub async fn kill_for_timeout(&self, signal: nix::sys::signal::Signal) -> bool {
        let mut inner = self.inner.lock().await;

        if inner.exit_status.is_some() {
            return false;
        }

        let is_container = inner.init_health.is_some();
        if let Some(ref handle) = inner.handle {
            if let Some(status) = Self::try_wait_exited(handle.pid(), is_container) {
                inner.exit_status = Some(status);
                return false;
            }

            let sent = handle.kill(signal).is_ok();
            if sent {
                inner.timed_out = true;
            }
            sent
        } else {
            false
        }
    }

    fn try_wait_exited(pid: nix::unistd::Pid, is_container: bool) -> Option<ExitStatus> {
        if is_container {
            let result = crate::container::zygote::ZYGOTE
                .get()
                .expect("zygote not started")
                .wait(pid)
                .ok()?;
            return Self::zygote_wait_result_to_exit_status(result);
        }

        Self::try_wait_direct(pid)
    }

    fn try_wait_direct(pid: nix::unistd::Pid) -> Option<ExitStatus> {
        use nix::sys::wait::{waitpid, WaitPidFlag, WaitStatus};

        match waitpid(pid, Some(WaitPidFlag::WNOHANG)) {
            Ok(WaitStatus::StillAlive) => None,
            Ok(WaitStatus::Exited(_, code)) => Some(ExitStatus::Code(code)),
            Ok(WaitStatus::Signaled(_, signal, _)) => Some(ExitStatus::Signal(signal)),
            Ok(other) => {
                tracing::warn!(pid = pid.as_raw(), status = ?other, "unexpected timeout pre-wait status");
                None
            }
            Err(e) => {
                tracing::warn!(pid = pid.as_raw(), error = %e, "timeout pre-wait failed");
                None
            }
        }
    }

    fn zygote_wait_result_to_exit_status(
        result: crate::container::zygote::WaitResult,
    ) -> Option<ExitStatus> {
        match result {
            crate::container::zygote::WaitResult::StillAlive => None,
            crate::container::zygote::WaitResult::Exited { code } => Some(ExitStatus::Code(code)),
            crate::container::zygote::WaitResult::Signaled { signal } => Some(ExitStatus::Signal(
                nix::sys::signal::Signal::try_from(signal)
                    .unwrap_or(nix::sys::signal::Signal::SIGKILL),
            )),
            crate::container::zygote::WaitResult::Failed { error } => {
                tracing::warn!(error = %error, "timeout zygote pre-wait failed");
                None
            }
        }
    }

    /// Resize PTY window.
    pub async fn resize_pty(
        &self,
        rows: u16,
        cols: u16,
        x_pixels: u16,
        y_pixels: u16,
    ) -> Result<(), Status> {
        use nix::libc::TIOCSWINSZ;
        use nix::pty::Winsize;

        let inner = self.inner.lock().await;

        let handle = inner
            .handle
            .as_ref()
            .ok_or_else(|| Status::failed_precondition("handle already consumed"))?;

        let controller = handle
            .pty_controller()
            .ok_or_else(|| Status::failed_precondition("not a PTY"))?;

        let winsize = Winsize {
            ws_row: rows,
            ws_col: cols,
            ws_xpixel: x_pixels,
            ws_ypixel: y_pixels,
        };

        // Send TIOCSWINSZ ioctl
        unsafe {
            if nix::libc::ioctl(controller.as_raw_fd(), TIOCSWINSZ, &winsize as *const _) == -1 {
                return Err(Status::internal("ioctl TIOCSWINSZ failed"));
            }
        }

        Ok(())
    }
}
