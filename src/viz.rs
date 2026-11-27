//! Classic audio-reactive GPU shaders for Now Playing.
//!
//! Pairs with `projectm.rs` (MilkDrop `.milk` presets) to provide classic retro
//! visualizations (`Classic` LED bars + scope, CRT `Oscilloscope`, and mirrored `Spectrum` bars).
//! Works on both OpenGL (`glow`) and `wgpu` (WGSL), matching `shader.rs`.

use std::sync::{Arc, Mutex};

use eframe::glow::{self, HasContext};

use crate::audio::spectrum::{BARS, WAVE_LEN};

pub const AUDIO_W: u32 = 128;
pub const AUDIO_H: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Preset {
    #[default]
    Classic,
    Oscilloscope,
    Spectrum,
}

impl Preset {
    pub const ALL: [Self; 3] = [Self::Classic, Self::Oscilloscope, Self::Spectrum];

    pub fn id(self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::Oscilloscope => "oscilloscope",
            Self::Spectrum => "spectrum",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Classic => "Classic",
            Self::Oscilloscope => "Oscilloscope",
            Self::Spectrum => "Spectrum",
        }
    }

    pub fn from_id(s: &str) -> Self {
        Self::ALL.iter().copied().find(|p| p.id() == s).unwrap_or_default()
    }

    pub fn index(self) -> f32 {
        match self {
            Self::Classic => 0.0,
            Self::Oscilloscope => 1.0,
            Self::Spectrum => 2.0,
        }
    }

    pub fn next(self) -> Self {
        let i = Self::ALL.iter().position(|&p| p == self).unwrap_or(0);
        Self::ALL[(i + 1) % Self::ALL.len()]
    }
}

#[derive(Clone)]
pub struct VizParams {
    pub time: f32,
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
    pub level: f32,
    pub preset: Preset,
    pub accent: [f32; 3],
    pub audio_rgba: Vec<u8>,
}

impl VizParams {
    pub fn build(time: f32, bars: &[f32; BARS], peaks: &[f32; BARS], wave: &[f32; WAVE_LEN], level: f32, preset: Preset, accent: egui::Color32) -> Self {
        let avg = |range: std::ops::Range<usize>| -> f32 {
            let len = range.len().max(1) as f32;
            bars[range].iter().sum::<f32>() / len
        };
        let bass = avg(0..6);
        let mid = avg(6..15);
        let treble = avg(15..BARS);

        let mut rgba = vec![0u8; (AUDIO_W * AUDIO_H * 4) as usize];
        for x in 0..AUDIO_W as usize {
            let f = x as f32 / (AUDIO_W - 1) as f32 * (BARS - 1) as f32;
            let i0 = (f.floor() as usize).min(BARS - 1);
            let i1 = (i0 + 1).min(BARS - 1);
            let frac = f - i0 as f32;
            let spec = bars[i0] * (1.0 - frac) + bars[i1] * frac;
            let peak = peaks[i0] * (1.0 - frac) + peaks[i1] * frac;
            let o = x * 4;
            rgba[o] = (spec.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[o + 1] = (peak.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[o + 2] = (level.clamp(0.0, 1.0) * 255.0) as u8;
            rgba[o + 3] = 255;
        }
        let row1 = (AUDIO_W * 4) as usize;
        for (x, &sample) in wave.iter().enumerate().take(AUDIO_W as usize) {
            let s = sample.clamp(-1.0, 1.0);
            let o = row1 + x * 4;
            rgba[o] = ((s * 0.5 + 0.5) * 255.0) as u8;
            rgba[o + 1] = (s.abs() * 255.0) as u8;
            rgba[o + 2] = 0;
            rgba[o + 3] = 255;
        }
        Self {
            time,
            bass,
            mid,
            treble,
            level,
            preset,
            accent: [accent.r() as f32 / 255.0, accent.g() as f32 / 255.0, accent.b() as f32 / 255.0],
            audio_rgba: rgba,
        }
    }
}

const VERTEX: &str = r#"
OUT vec2 v_uv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  v_uv = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"#;

const FRAGMENT: &str = r#"
precision highp float;
uniform sampler2D u_audio;
uniform float u_time;
uniform float u_bass;
uniform float u_mid;
uniform float u_treble;
uniform float u_level;
uniform float u_preset;
uniform vec2 u_resolution;
uniform vec3 u_accent;
IN vec2 v_uv;
#if NEW_SHADER_INTERFACE
out vec4 frag_color;
#define FRAG frag_color
#define TEX texture
#else
#define FRAG gl_FragColor
#define TEX texture2D
#endif

float specAt(float x) {
  return TEX(u_audio, vec2(clamp(x, 0.0, 1.0), 0.25)).r;
}
float peakAt(float x) {
  return TEX(u_audio, vec2(clamp(x, 0.0, 1.0), 0.25)).g;
}
float waveAt(float x) {
  return TEX(u_audio, vec2(clamp(x, 0.0, 1.0), 0.75)).r * 2.0 - 1.0;
}

// 0: Classic LED Spectrum + Glowing Oscilloscope
vec3 viz_classic(vec2 uv) {
  vec3 col = vec3(0.02, 0.025, 0.04);
  float scan = 0.92 + 0.08 * sin(uv.y * u_resolution.y * 1.5);

  float osc_y = 0.74;
  float wv = waveAt(uv.x) * 0.16;
  float d_osc = abs((1.0 - uv.y) - (osc_y + wv));
  float osc_core = 0.0055 / (d_osc + 0.0035);
  float osc_halo = 0.024 / (d_osc + 0.02);
  col += vec3(0.15, 1.0, 0.45) * osc_core * 0.95 + vec3(0.05, 0.75, 0.35) * osc_halo * 0.45;

  float area_y = (1.0 - uv.y) / 0.56;
  if (area_y >= 0.0 && area_y <= 1.0) {
    float cols = 32.0;
    float cx = uv.x * cols;
    float cell_x = fract(cx);
    float band_u = (floor(cx) + 0.5) / cols;
    float val = specAt(band_u);
    float pk = peakAt(band_u);

    float rows = 26.0;
    float cy = area_y * rows;
    float cell_y = fract(cy);
    float seg_y = (floor(cy) + 0.5) / rows;

    float in_bar = step(0.14, cell_x) * step(cell_x, 0.86) * step(0.18, cell_y) * step(cell_y, 0.85);
    if (in_bar > 0.5) {
      if (seg_y <= val) {
        vec3 led = mix(vec3(0.1, 0.95, 0.25), vec3(1.0, 0.92, 0.12), smoothstep(0.35, 0.72, seg_y));
        led = mix(led, vec3(1.0, 0.18, 0.15), smoothstep(0.72, 0.95, seg_y));
        col += led * 0.95;
      } else if (abs(seg_y - pk) < (0.7 / rows) && pk > 0.03) {
        col += vec3(0.95, 0.98, 1.0);
      } else {
        col += vec3(0.03, 0.045, 0.055);
      }
    }
  }
  return col * scan;
}

// 1: Retro CRT Phosphor Oscilloscope with graticule grid
vec3 viz_oscilloscope(vec2 uv) {
  vec3 col = vec3(0.015, 0.035, 0.025);
  float scan = 0.90 + 0.10 * sin(uv.y * u_resolution.y * 1.6);

  // Graticule grid
  vec2 g = abs(fract(uv * vec2(12.0, 8.0) - 0.5) - 0.5);
  float gx = 1.0 - smoothstep(0.0, 0.025, g.x);
  float gy = 1.0 - smoothstep(0.0, 0.025, g.y);
  float grid = max(gx, gy);
  float axes = max(1.0 - smoothstep(0.0, 0.004, abs(uv.x - 0.5)), 1.0 - smoothstep(0.0, 0.004, abs(uv.y - 0.5)));
  col += vec3(0.06, 0.22, 0.12) * (grid * 0.45 + axes * 0.75);

  // Primary bright phosphor beam + secondary subtle harmonic trace
  float y = 1.0 - uv.y;
  float w0 = waveAt(uv.x) * (0.34 + u_bass * 0.12);
  float w1 = waveAt(fract(uv.x + 0.015)) * 0.28;
  float d0 = abs(y - (0.5 + w0));
  float d1 = abs(y - (0.5 + w1));

  float core = 0.005 / (d0 + 0.003);
  float bloom = 0.032 / (d0 + 0.024);
  float ghost = 0.004 / (d1 + 0.006);

  col += vec3(0.75, 1.0, 0.85) * core * 0.85;
  col += vec3(0.10, 0.95, 0.42) * bloom * (0.65 + u_level * 0.6);
  col += vec3(0.08, 0.65, 0.30) * ghost * 0.45;
  return col * scan;
}

// 2: Hi-Fi Mirrored Neon Spectrum Bars with floor reflection & peak caps
vec3 viz_spectrum(vec2 uv) {
  vec3 col = vec3(0.025, 0.022, 0.04);
  float horizon = 0.34;
  float y = 1.0 - uv.y;

  // Subtle ambient glow from bass behind bars
  col += u_accent * (0.12 + u_bass * 0.18) * exp(-abs(y - horizon) * 4.5);

  float cols = 28.0;
  float cx = uv.x * cols;
  float cell_x = fract(cx);
  float band_u = (floor(cx) + 0.5) / cols;
  float val = specAt(band_u) * 0.56;
  float pk = peakAt(band_u) * 0.56;

  float in_x = step(0.16, cell_x) * step(cell_x, 0.84);
  if (in_x > 0.5) {
    if (y >= horizon) {
      float h = y - horizon;
      if (h <= val) {
        float t = clamp(h / max(val, 0.001), 0.0, 1.0);
        vec3 bar_col = mix(u_accent * 0.85 + vec3(0.08, 0.25, 0.45), vec3(0.45, 0.95, 1.0), t * 0.75);
        bar_col = mix(bar_col, vec3(1.0, 0.85, 0.95), smoothstep(0.75, 1.0, t) * 0.5);
        col += bar_col * 0.95;
      } else if (abs(h - pk) < 0.007 && pk > 0.02) {
        col += vec3(1.0, 1.0, 1.0) * 0.95;
      }
    } else {
      // Soft mirror reflection below horizon
      float rh = (horizon - y) * 1.45;
      if (rh <= val) {
        float fade = exp(-rh * 6.5) * 0.42;
        vec3 ref_col = mix(u_accent * 0.85 + vec3(0.08, 0.25, 0.45), vec3(0.45, 0.95, 1.0), 0.4);
        col += ref_col * fade;
      }
    }
  }

  // Horizon floor line
  col += mix(u_accent, vec3(0.4, 0.9, 1.0), 0.5) * (0.003 / (abs(y - horizon) + 0.003)) * 0.45;
  return col;
}

void main() {
  vec2 uv = v_uv;
  vec3 col;
  if (u_preset < 0.5) {
    col = viz_classic(uv);
  } else if (u_preset < 1.5) {
    col = viz_oscilloscope(uv);
  } else {
    col = viz_spectrum(uv);
  }
  col = col / (1.0 + col * 0.35);
  vec2 vc = uv - 0.5;
  col *= 1.0 - dot(vc, vc) * 0.35;
  FRAG = vec4(col, 1.0);
}
"#;

const WGSL: &str = r#"
struct U {
  time: f32,
  bass: f32,
  mid: f32,
  treble: f32,
  res_x: f32,
  res_y: f32,
  level: f32,
  preset: f32,
  accent_r: f32,
  accent_g: f32,
  accent_b: f32,
  _pad: f32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var t_audio: texture_2d<f32>;
@group(0) @binding(2) var s_audio: sampler;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VOut {
  let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o: VOut;
  o.uv = vec2<f32>(p.x, 1.0 - p.y);
  o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
  return o;
}

fn specAt(x: f32) -> f32 {
  return textureSample(t_audio, s_audio, vec2<f32>(clamp(x, 0.0, 1.0), 0.25)).r;
}
fn peakAt(x: f32) -> f32 {
  return textureSample(t_audio, s_audio, vec2<f32>(clamp(x, 0.0, 1.0), 0.25)).g;
}
fn waveAt(x: f32) -> f32 {
  return textureSample(t_audio, s_audio, vec2<f32>(clamp(x, 0.0, 1.0), 0.75)).r * 2.0 - 1.0;
}
fn accent_col() -> vec3<f32> {
  return vec3<f32>(u.accent_r, u.accent_g, u.accent_b);
}

fn viz_classic(uv: vec2<f32>) -> vec3<f32> {
  var col = vec3<f32>(0.02, 0.025, 0.04);
  let scan = 0.92 + 0.08 * sin(uv.y * u.res_y * 1.5);
  let osc_y = 0.74;
  let wv = waveAt(uv.x) * 0.16;
  let d_osc = abs((1.0 - uv.y) - (osc_y + wv));
  let osc_core = 0.0055 / (d_osc + 0.0035);
  let osc_halo = 0.024 / (d_osc + 0.02);
  col += vec3<f32>(0.15, 1.0, 0.45) * osc_core * 0.95 + vec3<f32>(0.05, 0.75, 0.35) * osc_halo * 0.45;

  let area_y = (1.0 - uv.y) / 0.56;
  if (area_y >= 0.0 && area_y <= 1.0) {
    let cols = 32.0;
    let cx = uv.x * cols;
    let cell_x = fract(cx);
    let band_u = (floor(cx) + 0.5) / cols;
    let val = specAt(band_u);
    let pk = peakAt(band_u);
    let rows = 26.0;
    let cy = area_y * rows;
    let cell_y = fract(cy);
    let seg_y = (floor(cy) + 0.5) / rows;
    let in_bar = step(0.14, cell_x) * step(cell_x, 0.86) * step(0.18, cell_y) * step(cell_y, 0.85);
    if (in_bar > 0.5) {
      if (seg_y <= val) {
        var led = mix(vec3<f32>(0.1, 0.95, 0.25), vec3<f32>(1.0, 0.92, 0.12), smoothstep(0.35, 0.72, seg_y));
        led = mix(led, vec3<f32>(1.0, 0.18, 0.15), smoothstep(0.72, 0.95, seg_y));
        col += led * 0.95;
      } else if (abs(seg_y - pk) < (0.7 / rows) && pk > 0.03) {
        col += vec3<f32>(0.95, 0.98, 1.0);
      } else {
        col += vec3<f32>(0.03, 0.045, 0.055);
      }
    }
  }
  return col * scan;
}

fn viz_oscilloscope(uv: vec2<f32>) -> vec3<f32> {
  var col = vec3<f32>(0.015, 0.035, 0.025);
  let scan = 0.90 + 0.10 * sin(uv.y * u.res_y * 1.6);
  let g = abs(fract(uv * vec2<f32>(12.0, 8.0) - 0.5) - 0.5);
  let gx = 1.0 - smoothstep(0.0, 0.025, g.x);
  let gy = 1.0 - smoothstep(0.0, 0.025, g.y);
  let grid = max(gx, gy);
  let axes = max(1.0 - smoothstep(0.0, 0.004, abs(uv.x - 0.5)), 1.0 - smoothstep(0.0, 0.004, abs(uv.y - 0.5)));
  col += vec3<f32>(0.06, 0.22, 0.12) * (grid * 0.45 + axes * 0.75);

  let y = 1.0 - uv.y;
  let w0 = waveAt(uv.x) * (0.34 + u.bass * 0.12);
  let w1 = waveAt(fract(uv.x + 0.015)) * 0.28;
  let d0 = abs(y - (0.5 + w0));
  let d1 = abs(y - (0.5 + w1));
  let core = 0.005 / (d0 + 0.003);
  let bloom = 0.032 / (d0 + 0.024);
  let ghost = 0.004 / (d1 + 0.006);
  col += vec3<f32>(0.75, 1.0, 0.85) * core * 0.85;
  col += vec3<f32>(0.10, 0.95, 0.42) * bloom * (0.65 + u.level * 0.6);
  col += vec3<f32>(0.08, 0.65, 0.30) * ghost * 0.45;
  return col * scan;
}

fn viz_spectrum(uv: vec2<f32>) -> vec3<f32> {
  var col = vec3<f32>(0.025, 0.022, 0.04);
  let horizon = 0.34;
  let y = 1.0 - uv.y;
  col += accent_col() * (0.12 + u.bass * 0.18) * exp(-abs(y - horizon) * 4.5);

  let cols = 28.0;
  let cx = uv.x * cols;
  let cell_x = fract(cx);
  let band_u = (floor(cx) + 0.5) / cols;
  let val = specAt(band_u) * 0.56;
  let pk = peakAt(band_u) * 0.56;
  let in_x = step(0.16, cell_x) * step(cell_x, 0.84);
  if (in_x > 0.5) {
    if (y >= horizon) {
      let h = y - horizon;
      if (h <= val) {
        let t = clamp(h / max(val, 0.001), 0.0, 1.0);
        var bar_col = mix(accent_col() * 0.85 + vec3<f32>(0.08, 0.25, 0.45), vec3<f32>(0.45, 0.95, 1.0), t * 0.75);
        bar_col = mix(bar_col, vec3<f32>(1.0, 0.85, 0.95), smoothstep(0.75, 1.0, t) * 0.5);
        col += bar_col * 0.95;
      } else if (abs(h - pk) < 0.007 && pk > 0.02) {
        col += vec3<f32>(1.0, 1.0, 1.0) * 0.95;
      }
    } else {
      let rh = (horizon - y) * 1.45;
      if (rh <= val) {
        let fade = exp(-rh * 6.5) * 0.42;
        let ref_col = mix(accent_col() * 0.85 + vec3<f32>(0.08, 0.25, 0.45), vec3<f32>(0.45, 0.95, 1.0), 0.4);
        col += ref_col * fade;
      }
    }
  }
  col += mix(accent_col(), vec3<f32>(0.4, 0.9, 1.0), 0.5) * (0.003 / (abs(y - horizon) + 0.003)) * 0.45;
  return col;
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
  let uv = in.uv;
  var col: vec3<f32>;
  if (u.preset < 0.5) {
    col = viz_classic(uv);
  } else if (u.preset < 1.5) {
    col = viz_oscilloscope(uv);
  } else {
    col = viz_spectrum(uv);
  }
  col = col / (1.0 + col * 0.35);
  let vc = uv - 0.5;
  col *= 1.0 - dot(vc, vc) * 0.35;
  return vec4<f32>(col, 1.0);
}
"#;

const UNIFORMS: [&str; 9] = ["u_audio", "u_time", "u_bass", "u_mid", "u_treble", "u_level", "u_preset", "u_resolution", "u_accent"];

struct Gl {
    program: glow::Program,
    vao: glow::VertexArray,
    tex: glow::Texture,
    loc: [Option<glow::UniformLocation>; UNIFORMS.len()],
}

struct Wgpu {
    pipeline: wgpu::RenderPipeline,
    tex: wgpu::Texture,
    uniforms: wgpu::Buffer,
    group: wgpu::BindGroup,
}

#[derive(Clone)]
pub struct Visualizer {
    gl: Arc<Mutex<Option<Gl>>>,
    wgpu: bool,
}

impl Visualizer {
    pub fn new_wgpu(rs: &eframe::egui_wgpu::RenderState) -> Self {
        let device = &rs.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("viz"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("viz"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viz"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("viz"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: rs.target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viz audio"),
            size: wgpu::Extent3d { width: AUDIO_W, height: AUDIO_H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("viz"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viz uniforms"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viz"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        rs.renderer.write().callback_resources.insert(Wgpu { pipeline, tex, uniforms, group });
        Self { gl: Default::default(), wgpu: true }
    }

    pub fn new(gl: &glow::Context) -> anyhow::Result<Self> {
        let version = eframe::egui_glow::ShaderVersion::get(gl);
        let header = format!(
            "{}\n#define NEW_SHADER_INTERFACE {}\n{}\n",
            version.version_declaration(),
            version.is_new_shader_interface() as i32,
            if version.is_new_shader_interface() { "#define IN in\n#define OUT out" } else { "#define IN varying\n#define OUT varying" }
        );
        unsafe {
            let program = gl.create_program().map_err(anyhow::Error::msg)?;
            let mut shaders = Vec::new();
            for (kind, src) in [(glow::VERTEX_SHADER, VERTEX), (glow::FRAGMENT_SHADER, FRAGMENT)] {
                let s = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
                gl.shader_source(s, &format!("{header}{src}"));
                gl.compile_shader(s);
                anyhow::ensure!(gl.get_shader_compile_status(s), "viz shader: {}", gl.get_shader_info_log(s));
                gl.attach_shader(program, s);
                shaders.push(s);
            }
            gl.link_program(program);
            anyhow::ensure!(gl.get_program_link_status(program), "viz link: {}", gl.get_program_info_log(program));
            for s in shaders {
                gl.detach_shader(program, s);
                gl.delete_shader(s);
            }
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            let tex = gl.create_texture().map_err(anyhow::Error::msg)?;
            gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            for (p, v) in [
                (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
                (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
                (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, p, v as i32);
            }
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                AUDIO_W as i32,
                AUDIO_H as i32,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(None),
            );
            let loc = UNIFORMS.map(|n| gl.get_uniform_location(program, n));
            Ok(Self { gl: Arc::new(Mutex::new(Some(Gl { program, vao, tex, loc }))), wgpu: false })
        }
    }

    pub fn paint(&self, painter: &egui::Painter, rect: egui::Rect, p: VizParams) {
        if self.wgpu {
            painter.add(eframe::egui_wgpu::Callback::new_paint_callback(rect, WgpuPaint { rect, p }));
            return;
        }
        let gl_state = self.gl.clone();
        let cb = eframe::egui_glow::CallbackFn::new(move |info, painter| {
            let gl = painter.gl();
            let mut guard = gl_state.lock().unwrap();
            let Some(s) = guard.as_mut() else { return };
            unsafe {
                gl.use_program(Some(s.program));
                gl.bind_vertex_array(Some(s.vao));
                let [audio, time, bass, mid, treble, level, preset, resolution, accent] = s.loc.each_ref();
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_2D, Some(s.tex));
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    0,
                    0,
                    AUDIO_W as i32,
                    AUDIO_H as i32,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(Some(&p.audio_rgba)),
                );
                gl.uniform_1_i32(audio.as_ref(), 0);
                gl.uniform_1_f32(time.as_ref(), p.time);
                gl.uniform_1_f32(bass.as_ref(), p.bass);
                gl.uniform_1_f32(mid.as_ref(), p.mid);
                gl.uniform_1_f32(treble.as_ref(), p.treble);
                gl.uniform_1_f32(level.as_ref(), p.level);
                gl.uniform_1_f32(preset.as_ref(), p.preset.index());
                let vp = info.viewport_in_pixels();
                gl.uniform_2_f32(resolution.as_ref(), vp.width_px as f32, vp.height_px as f32);
                gl.uniform_3_f32(accent.as_ref(), p.accent[0], p.accent[1], p.accent[2]);
                gl.draw_arrays(glow::TRIANGLES, 0, 3);
            }
        });
        painter.add(egui::PaintCallback { rect, callback: Arc::new(cb) });
    }

    pub fn destroy(&self, gl: &glow::Context) {
        if let Some(s) = self.gl.lock().unwrap().take() {
            unsafe {
                gl.delete_program(s.program);
                gl.delete_vertex_array(s.vao);
                gl.delete_texture(s.tex);
            }
        }
    }
}

struct WgpuPaint {
    rect: egui::Rect,
    p: VizParams,
}

impl eframe::egui_wgpu::CallbackTrait for WgpuPaint {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &eframe::egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut eframe::egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(s) = resources.get::<Wgpu>() else { return Vec::new() };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &s.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &self.p.audio_rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * AUDIO_W), rows_per_image: Some(AUDIO_H) },
            wgpu::Extent3d { width: AUDIO_W, height: AUDIO_H, depth_or_array_layers: 1 },
        );
        let px = self.rect.size() * screen.pixels_per_point;
        let u = [
            self.p.time,
            self.p.bass,
            self.p.mid,
            self.p.treble,
            px.x,
            px.y,
            self.p.level,
            self.p.preset.index(),
            self.p.accent[0],
            self.p.accent[1],
            self.p.accent[2],
            0.0,
        ];
        queue.write_buffer(&s.uniforms, 0, &u.iter().flat_map(|f| f.to_ne_bytes()).collect::<Vec<u8>>());
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, resources: &eframe::egui_wgpu::CallbackResources) {
        let Some(s) = resources.get::<Wgpu>() else { return };
        pass.set_pipeline(&s.pipeline);
        pass.set_bind_group(0, &s.group, &[]);
        pass.draw(0..3, 0..1);
    }
}
