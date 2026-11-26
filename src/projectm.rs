//! MilkDrop `.milk` preset visualization engine via statically linked `projectM` v4.
//!
//! Enabled automatically when `build.rs` finds static `libprojectM-4` (`cfg(has_projectm)`).
//! Works on Linux, macOS, and Windows with the OpenGL (`glow`) renderer, and includes an
//! on-demand downloader for the open-source Cream of the Crop `.milk` preset pack.

use std::path::Path;

/// GitHub archive of the curated Cream of the Crop MilkDrop preset pack (~23 MB zip).
const PRESET_PACK_URL: &str = "https://codeload.github.com/projectM-visualizer/presets-cream-of-the-crop/zip/refs/heads/master";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackState {
    Idle,
    Downloading,
    Failed(String),
}

/// Download and unpack `.milk` presets into `<presets_dir>/cream-of-the-crop`.
/// Uses `zip::ZipFile::enclosed_name` to prevent path traversal and only extracts `.milk` files.
pub async fn download_preset_pack(http: reqwest::Client, presets_dir: std::path::PathBuf) -> anyhow::Result<usize> {
    log::info!("projectM: downloading preset pack from {PRESET_PACK_URL}");
    let bytes = http
        .get(PRESET_PACK_URL)
        .timeout(std::time::Duration::from_secs(300))
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;
    tokio::task::spawn_blocking(move || unpack_milk_zip(&bytes, &presets_dir.join("cream-of-the-crop"))).await?
}

fn unpack_milk_zip(bytes: &[u8], dest: &Path) -> anyhow::Result<usize> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes))?;
    std::fs::create_dir_all(dest)?;
    let mut count = 0usize;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(rel) = entry.enclosed_name() else { continue };
        let is_milk = rel.extension().is_some_and(|e| e.eq_ignore_ascii_case("milk"));
        if !is_milk {
            continue;
        }
        // Strip the top-level GitHub archive folder (`presets-cream-of-the-crop-master/`).
        let stripped: std::path::PathBuf = rel.components().skip(1).collect();
        if stripped.as_os_str().is_empty() {
            continue;
        }
        let out_path = dest.join(stripped);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut out = std::fs::File::create(&out_path)?;
        std::io::copy(&mut entry, &mut out)?;
        count += 1;
    }
    anyhow::ensure!(count > 0, "preset archive contained no .milk files");
    log::info!("projectM: unpacked {count} .milk presets into {}", dest.display());
    Ok(count)
}

#[cfg(has_projectm)]
mod imp {
    use std::ffi::{CStr, CString, c_char, c_float, c_int, c_uint, c_void};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use eframe::glow::{self, HasContext};

    use super::PackState;

    type ProjectmHandle = *mut c_void;
    type PlaylistHandle = *mut c_void;

    const PROJECTM_STEREO: c_int = 2;

    unsafe extern "C" {
        fn projectm_create() -> ProjectmHandle;
        fn projectm_destroy(instance: ProjectmHandle);
        fn projectm_set_window_size(instance: ProjectmHandle, width: usize, height: usize);
        fn projectm_set_fps(instance: ProjectmHandle, fps: i32);
        fn projectm_set_preset_duration(instance: ProjectmHandle, seconds: f64);
        fn projectm_set_soft_cut_duration(instance: ProjectmHandle, seconds: f64);
        fn projectm_set_hard_cut_enabled(instance: ProjectmHandle, enabled: bool);
        fn projectm_set_hard_cut_duration(instance: ProjectmHandle, seconds: f64);
        fn projectm_set_hard_cut_sensitivity(instance: ProjectmHandle, sensitivity: c_float);
        fn projectm_set_beat_sensitivity(instance: ProjectmHandle, sensitivity: c_float);
        fn projectm_set_aspect_correction(instance: ProjectmHandle, enabled: bool);
        fn projectm_set_preset_locked(instance: ProjectmHandle, lock: bool);
        fn projectm_pcm_add_float(instance: ProjectmHandle, samples: *const c_float, count: c_uint, channels: c_int);
        fn projectm_opengl_render_frame(instance: ProjectmHandle);

        fn projectm_playlist_create(projectm_instance: ProjectmHandle) -> PlaylistHandle;
        fn projectm_playlist_destroy(instance: PlaylistHandle);
        fn projectm_playlist_clear(instance: PlaylistHandle);
        fn projectm_playlist_add_path(instance: PlaylistHandle, path: *const c_char, recurse_subdirs: bool, allow_duplicates: bool) -> u32;
        fn projectm_playlist_set_shuffle(instance: PlaylistHandle, shuffle: bool);
        fn projectm_playlist_size(instance: PlaylistHandle) -> u32;
        fn projectm_playlist_get_position(instance: PlaylistHandle) -> u32;
        fn projectm_playlist_item(instance: PlaylistHandle, index: u32) -> *mut c_char;
        fn projectm_playlist_free_string(string: *mut c_char);
        fn projectm_playlist_play_next(instance: PlaylistHandle, hard_cut: bool) -> u32;
        fn projectm_playlist_play_previous(instance: PlaylistHandle, hard_cut: bool) -> u32;
    }

    #[derive(Clone, Copy)]
    pub enum Cmd {
        Next,
        Prev,
        Lock(bool),
        Reload,
    }

    struct Inner {
        pm: ProjectmHandle,
        pl: PlaylistHandle,
        width: usize,
        height: usize,
        preset_count: u32,
        current_name: String,
        locked: bool,
        pending_cmds: Vec<Cmd>,
        presets_dir: PathBuf,
        initialized: bool,
        pack_state: PackState,
    }

    // SAFETY: All projectM calls happen exclusively inside the egui_glow paint callback on the GL thread.
    unsafe impl Send for Inner {}

    #[derive(Clone)]
    pub struct MilkDrop {
        inner: Arc<Mutex<Option<Inner>>>,
    }

    impl MilkDrop {
        pub const AVAILABLE: bool = true;

        pub fn new(presets_dir: PathBuf) -> Self {
            Self {
                inner: Arc::new(Mutex::new(Some(Inner {
                    pm: std::ptr::null_mut(),
                    pl: std::ptr::null_mut(),
                    width: 0,
                    height: 0,
                    preset_count: 0,
                    current_name: String::new(),
                    locked: false,
                    pending_cmds: Vec::new(),
                    presets_dir,
                    initialized: false,
                    pack_state: PackState::Idle,
                }))),
            }
        }

        pub fn next(&self) {
            if let Some(s) = self.inner.lock().unwrap().as_mut() {
                s.pending_cmds.push(Cmd::Next);
            }
        }

        pub fn prev(&self) {
            if let Some(s) = self.inner.lock().unwrap().as_mut() {
                s.pending_cmds.push(Cmd::Prev);
            }
        }

        pub fn toggle_lock(&self) -> bool {
            if let Some(s) = self.inner.lock().unwrap().as_mut() {
                s.locked = !s.locked;
                let l = s.locked;
                s.pending_cmds.push(Cmd::Lock(l));
                return l;
            }
            false
        }

        pub fn locked(&self) -> bool {
            self.inner.lock().unwrap().as_ref().is_some_and(|s| s.locked)
        }

        pub fn preset_name(&self) -> String {
            self.inner.lock().unwrap().as_ref().map(|s| s.current_name.clone()).unwrap_or_default()
        }

        pub fn has_presets(&self) -> bool {
            self.inner.lock().unwrap().as_ref().is_some_and(|s| !s.initialized || s.preset_count > 0)
        }

        pub fn pack_state(&self) -> PackState {
            self.inner.lock().unwrap().as_ref().map_or(PackState::Idle, |s| s.pack_state.clone())
        }

        pub fn start_download(&self, http: reqwest::Client, wake: impl Fn() + Send + 'static) {
            let dir = {
                let mut guard = self.inner.lock().unwrap();
                let Some(s) = guard.as_mut() else { return };
                if matches!(s.pack_state, PackState::Downloading) {
                    return;
                }
                s.pack_state = PackState::Downloading;
                s.presets_dir.clone()
            };
            let this = self.clone();
            std::thread::Builder::new()
                .name("milkdrop-presets".into())
                .spawn(move || {
                    let res = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(anyhow::Error::from)
                        .and_then(|rt| rt.block_on(super::download_preset_pack(http, dir)));
                    if let Some(s) = this.inner.lock().unwrap().as_mut() {
                        match res {
                            Ok(_) => {
                                s.pack_state = PackState::Idle;
                                s.pending_cmds.push(Cmd::Reload);
                            }
                            Err(e) => {
                                log::warn!("projectM: preset download failed: {e:#}");
                                s.pack_state = PackState::Failed(format!("{e:#}"));
                            }
                        }
                    }
                    wake();
                })
                .ok();
        }

        pub fn paint(&self, painter: &egui::Painter, rect: egui::Rect, pcm_chunks: Vec<[f32; 1024]>) {
            let state = self.inner.clone();
            let cb = eframe::egui_glow::CallbackFn::new(move |info, painter| {
                let gl = painter.gl();
                let mut guard = state.lock().unwrap();
                let Some(s) = guard.as_mut() else { return };

                let vp = info.viewport_in_pixels();
                let w = vp.width_px.max(64) as usize;
                let h = vp.height_px.max(64) as usize;

                unsafe {
                    let mut prev_vp = [0i32; 4];
                    gl.get_parameter_i32_slice(glow::VIEWPORT, &mut prev_vp);
                    let mut prev_scissor = [0i32; 4];
                    gl.get_parameter_i32_slice(glow::SCISSOR_BOX, &mut prev_scissor);
                    let prev_scissor_on = gl.is_enabled(glow::SCISSOR_TEST);
                    let prev_blend = gl.is_enabled(glow::BLEND);
                    let prev_depth = gl.is_enabled(glow::DEPTH_TEST);
                    let prev_cull = gl.is_enabled(glow::CULL_FACE);

                    if !s.initialized {
                        s.initialized = true;
                        let pm = projectm_create();
                        if !pm.is_null() {
                            projectm_set_window_size(pm, w, h);
                            projectm_set_fps(pm, 60);
                            projectm_set_preset_duration(pm, 25.0);
                            projectm_set_soft_cut_duration(pm, 4.0);
                            projectm_set_hard_cut_enabled(pm, true);
                            projectm_set_hard_cut_duration(pm, 12.0);
                            projectm_set_hard_cut_sensitivity(pm, 2.0);
                            projectm_set_beat_sensitivity(pm, 1.2);
                            projectm_set_aspect_correction(pm, true);
                            let pl = projectm_playlist_create(pm);
                            s.pm = pm;
                            s.pl = pl;
                            s.width = w;
                            s.height = h;
                            reload_playlist(s);
                        } else {
                            log::warn!("projectM: failed to create instance on current GL context");
                        }
                    }

                    if !s.pm.is_null() {
                        if s.width != w || s.height != h {
                            projectm_set_window_size(s.pm, w, h);
                            s.width = w;
                            s.height = h;
                        }

                        for cmd in std::mem::take(&mut s.pending_cmds) {
                            match cmd {
                                Cmd::Next if !s.pl.is_null() && s.preset_count > 0 => {
                                    projectm_playlist_play_next(s.pl, false);
                                }
                                Cmd::Prev if !s.pl.is_null() && s.preset_count > 0 => {
                                    projectm_playlist_play_previous(s.pl, false);
                                }
                                Cmd::Lock(lock) => {
                                    projectm_set_preset_locked(s.pm, lock);
                                }
                                Cmd::Reload => {
                                    reload_playlist(s);
                                }
                                _ => {}
                            }
                        }

                        for chunk in &pcm_chunks {
                            projectm_pcm_add_float(s.pm, chunk.as_ptr(), (chunk.len() / 2) as c_uint, PROJECTM_STEREO);
                        }

                        gl.disable(glow::SCISSOR_TEST);
                        projectm_opengl_render_frame(s.pm);
                        refresh_name(s);
                    }

                    gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                    gl.bind_vertex_array(None);
                    gl.use_program(None);
                    gl.active_texture(glow::TEXTURE0);
                    gl.viewport(prev_vp[0], prev_vp[1], prev_vp[2], prev_vp[3]);
                    gl.scissor(prev_scissor[0], prev_scissor[1], prev_scissor[2], prev_scissor[3]);
                    if prev_scissor_on {
                        gl.enable(glow::SCISSOR_TEST);
                    } else {
                        gl.disable(glow::SCISSOR_TEST);
                    }
                    if prev_blend {
                        gl.enable(glow::BLEND);
                    } else {
                        gl.disable(glow::BLEND);
                    }
                    if prev_depth {
                        gl.enable(glow::DEPTH_TEST);
                    } else {
                        gl.disable(glow::DEPTH_TEST);
                    }
                    if prev_cull {
                        gl.enable(glow::CULL_FACE);
                    } else {
                        gl.disable(glow::CULL_FACE);
                    }
                }
            });
            painter.add(egui::PaintCallback { rect, callback: Arc::new(cb) });
        }

        pub fn destroy(&self) {
            if let Some(s) = self.inner.lock().unwrap().take() {
                unsafe {
                    if !s.pl.is_null() {
                        projectm_playlist_destroy(s.pl);
                    }
                    if !s.pm.is_null() {
                        projectm_destroy(s.pm);
                    }
                }
            }
        }
    }

    unsafe fn reload_playlist(s: &mut Inner) {
        if s.pl.is_null() {
            return;
        }
        unsafe {
            projectm_playlist_clear(s.pl);
            projectm_playlist_set_shuffle(s.pl, true);
            if let Ok(cpath) = CString::new(s.presets_dir.to_string_lossy().as_bytes()) {
                let added = projectm_playlist_add_path(s.pl, cpath.as_ptr(), true, false);
                log::info!("projectM: loaded {added} presets from {}", s.presets_dir.display());
            }
            s.preset_count = projectm_playlist_size(s.pl);
            if s.preset_count > 0 {
                projectm_playlist_play_next(s.pl, true);
            }
            refresh_name(s);
        }
    }

    unsafe fn refresh_name(s: &mut Inner) {
        if s.pl.is_null() || s.preset_count == 0 {
            s.current_name.clear();
            return;
        }
        let idx = unsafe { projectm_playlist_get_position(s.pl) };
        let ptr = unsafe { projectm_playlist_item(s.pl, idx) };
        if !ptr.is_null() {
            if let Ok(raw) = unsafe { CStr::from_ptr(ptr) }.to_str() {
                s.current_name = Path::new(raw)
                    .file_stem()
                    .map(|f| f.to_string_lossy().into_owned())
                    .unwrap_or_else(|| raw.to_owned());
            }
            unsafe { projectm_playlist_free_string(ptr) };
        }
    }
}

#[cfg(not(has_projectm))]
mod imp {
    use std::path::PathBuf;

    use super::PackState;

    #[derive(Clone)]
    pub struct MilkDrop;

    impl MilkDrop {
        pub const AVAILABLE: bool = false;

        pub fn new(_presets_dir: PathBuf) -> Self { Self }
        pub fn next(&self) {}
        pub fn prev(&self) {}
        pub fn toggle_lock(&self) -> bool { false }
        pub fn locked(&self) -> bool { false }
        pub fn preset_name(&self) -> String { String::new() }
        pub fn has_presets(&self) -> bool { false }
        pub fn pack_state(&self) -> PackState { PackState::Idle }
        pub fn start_download(&self, _http: reqwest::Client, _wake: impl Fn() + Send + 'static) {}
        pub fn paint(&self, _painter: &egui::Painter, _rect: egui::Rect, _pcm: Vec<[f32; 1024]>) {}
        pub fn destroy(&self) {}
    }
}

pub use imp::MilkDrop;
