//! Authentic Winamp MilkDrop visualization engine via statically linked `projectM` v4.
//!
//! Renders `.milk` preset packs (e.g. Cream of the Crop in `<data_dir>/presets`) directly
//! inside the OpenGL (`glow`) context while saving and restoring GL state so `egui_glow`
//! draws cleanly over the top.

#[cfg(target_os = "linux")]
mod imp {
    use std::ffi::{CStr, CString, c_char, c_float, c_int, c_uint, c_void};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use eframe::glow::{self, HasContext};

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
    }

    // SAFETY: All projectM calls happen exclusively inside the egui_glow paint callback on the GL thread.
    unsafe impl Send for Inner {}

    #[derive(Clone)]
    pub struct MilkDrop {
        inner: Arc<Mutex<Option<Inner>>>,
    }

    impl MilkDrop {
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

        pub fn preset_count(&self) -> u32 {
            self.inner.lock().unwrap().as_ref().map_or(0, |s| s.preset_count)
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
                    // Save key OpenGL state that projectM mutates.
                    let mut prev_vp = [0i32; 4];
                    gl.get_parameter_i32_slice(glow::VIEWPORT, &mut prev_vp);
                    let mut prev_scissor = [0i32; 4];
                    gl.get_parameter_i32_slice(glow::SCISSOR_BOX, &mut prev_scissor);
                    let prev_scissor_on = gl.is_enabled(glow::SCISSOR_TEST);
                    let prev_blend = gl.is_enabled(glow::BLEND);
                    let prev_depth = gl.is_enabled(glow::DEPTH_TEST);
                    let prev_cull = gl.is_enabled(glow::CULL_FACE);

                    // Lazy-initialize projectM on the GL thread the first time the visualizer opens.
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
                            if !pl.is_null() {
                                projectm_playlist_set_shuffle(pl, true);
                                if let Ok(cpath) = CString::new(s.presets_dir.to_string_lossy().as_bytes()) {
                                    let added = projectm_playlist_add_path(pl, cpath.as_ptr(), true, false);
                                    log::info!("projectM: loaded {added} presets from {}", s.presets_dir.display());
                                }
                                s.preset_count = projectm_playlist_size(pl);
                                if s.preset_count > 0 {
                                    projectm_playlist_play_next(pl, true);
                                }
                            }
                            s.pm = pm;
                            s.pl = pl;
                            s.width = w;
                            s.height = h;
                            refresh_name(s);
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

                    // Restore OpenGL state for egui_glow.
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

    unsafe fn refresh_name(s: &mut Inner) {
        if s.pl.is_null() || s.preset_count == 0 {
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

#[cfg(not(target_os = "linux"))]
mod imp {
    use std::path::PathBuf;

    #[derive(Clone)]
    pub struct MilkDrop;

    impl MilkDrop {
        pub fn new(_presets_dir: PathBuf) -> Self { Self }
        pub fn next(&self) {}
        pub fn prev(&self) {}
        pub fn toggle_lock(&self) -> bool { false }
        pub fn locked(&self) -> bool { false }
        pub fn preset_name(&self) -> String { String::new() }
        pub fn preset_count(&self) -> u32 { 0 }
        pub fn paint(&self, _painter: &egui::Painter, _rect: egui::Rect, _pcm: Vec<[f32; 1024]>) {}
        pub fn destroy(&self) {}
    }
}

pub use imp::MilkDrop;
