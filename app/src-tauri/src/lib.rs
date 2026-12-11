use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{Manager, RunEvent, State};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConnection {
    pub host: String,
    pub port: u16,
    pub token: String,
    pub workspace: String,
}

struct EngineState {
    connection: Mutex<Option<EngineConnection>>,
    child: Mutex<Option<Child>>,
}

impl EngineState {
    fn shutdown(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                // Gracefully signal SIGTERM on Unix so Python runs cam.exit() and closes USB PTP cleanly
                #[cfg(unix)]
                {
                    let pid = child.id().to_string();
                    let _ = Command::new("kill").args(["-TERM", &pid]).status();
                    for _ in 0..15 {
                        if let Ok(Some(_)) = child.try_wait() {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

fn spawn_engine() -> Result<(Child, EngineConnection), String> {
    // 1. Prefer bundled sidecar binary alongside the executable (production bundle)
    let bundled = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("filmdesk-engine")));

    let mut cmd = if let Some(bin) = bundled.filter(|p| p.is_file()) {
        let mut c = Command::new(bin);
        c.arg("serve")
            .arg("--port")
            .arg("0")
            .arg("--auto-usb")
            .arg("--watch-stdin");
        c
    } else {
        // 2. Development fallback: locate ../engine/.venv/bin/python + ../engine/main.py
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir
            .parent()
            .and_then(|p| p.parent())
            .ok_or_else(|| "无法定位 FilmDesk 引擎目录".to_string())?;
        let engine_dir = repo_root.join("engine");
        let venv_python = if cfg!(windows) {
            engine_dir.join(".venv").join("Scripts").join("python.exe")
        } else {
            engine_dir.join(".venv").join("bin").join("python")
        };
        let python = if venv_python.is_file() {
            venv_python
        } else {
            PathBuf::from("python3")
        };
        let mut c = Command::new(python);
        c.current_dir(&engine_dir)
            .env("PYTHONPATH", &engine_dir)
            .arg(engine_dir.join("main.py"))
            .arg("serve")
            .arg("--port")
            .arg("0")
            .arg("--auto-usb")
            .arg("--watch-stdin");
        c
    };

    // Keep stdin piped so Python watchdog exits cleanly if Tauri exits or reloads
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("启动本地引擎进程失败: {}", e))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "无法读取本地引擎握手输出".to_string())?;

    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    for _ in 0..30 {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("读取引擎握手失败: {}", e))?;
        if n == 0 {
            break;
        }
        if let Some(json_str) = line.trim().strip_prefix("FILMDESK_READY ") {
            let conn: EngineConnection = serde_json::from_str(json_str)
                .map_err(|e| format!("解析引擎握手 JSON 失败: {}", e))?;
            // Drain remaining stdout in a background thread so the pipe never blocks
            std::thread::spawn(move || {
                let mut sink = String::new();
                while reader.read_line(&mut sink).unwrap_or(0) > 0 {
                    sink.clear();
                }
            });
            return Ok((child, conn));
        }
    }

    let _ = child.kill();
    Err("本地引擎未返回就绪握手信息".to_string())
}

#[tauri::command]
fn get_engine_connection(state: State<'_, EngineState>) -> Result<EngineConnection, String> {
    state
        .connection
        .lock()
        .map_err(|_| "引擎状态锁异常".to_string())?
        .clone()
        .ok_or_else(|| "本地引擎尚未就绪".to_string())
}

#[tauri::command]
fn open_in_file_manager(path: String) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let status = Command::new("open").arg(&path).status();
    #[cfg(target_os = "linux")]
    let status = Command::new("xdg-open").arg(&path).status();
    #[cfg(target_os = "windows")]
    let status = Command::new("explorer").arg(&path).status();

    status
        .map_err(|e| format!("打开目录失败: {}", e))?
        .success()
        .then_some(())
        .ok_or_else(|| "文件管理器未能打开该路径".to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(EngineState {
            connection: Mutex::new(None),
            child: Mutex::new(None),
        })
        .setup(|app| {
            let state = app.state::<EngineState>();
            match spawn_engine() {
                Ok((child, conn)) => {
                    *state.child.lock().unwrap() = Some(child);
                    *state.connection.lock().unwrap() = Some(conn);
                }
                Err(err) => {
                    eprintln!("[FilmDesk] Sidecar startup error: {}", err);
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_engine_connection,
            open_in_file_manager
        ])
        .build(tauri::generate_context!())
        .expect("error while building FilmDesk Tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<EngineState>() {
                state.shutdown();
            }
        }
    });
}
