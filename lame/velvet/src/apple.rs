//! Safe Rust FFI wrappers for Apple Accelerate (vDSP FFT + AMX/SME SGEMM) and Metal GPU compute.
//! Only compiled when `feature = "apple"` on Apple targets (`target_vendor = "apple"`).

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::{Mutex, MutexGuard};

static PSY_LOCK: Mutex<()> = Mutex::new(());
static FB_LOCK: Mutex<()> = Mutex::new(());
static EVAL_LOCK: [Mutex<()>; 2] = [Mutex::new(()), Mutex::new(())];
static POLISH_LOCK: [Mutex<()>; 2] = [Mutex::new(()), Mutex::new(())];

/// GPU band-curve evaluation task descriptor (matches `BandTask` in `src/apple.m`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BandTask {
    pub gr_idx: u32,
    pub start: u32,
    pub len: u32,
    pub e_start: i32,
    pub n_steps: u32,
    pub out_off: u32,
    pub peak_root: f32,
    pub d_empty: f32,
    pub w_noise: f32,
    pub w_energy: f32,
    pub w_loss: f32,
    pub w_scale: f32,
    pub w_matter: f32,
    pub w_power: f32,
    pub round: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VbrGrTask {
    pub gr_idx: u32,
    pub price: f32,
    pub up: f32,
    pub top: i32,
    pub edges: [u32; 23],
    pub spare_band: f32,
    pub zero: [i32; 22],
    pub d_empty: [f32; 22],
    pub r_empty: [f32; 22],
    pub energy: [f32; 22],
    pub hi: [u32; 22],
    pub out_off: [u32; 22],
    pub n_steps: [u32; 22],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VbrGrOut {
    pub ix: [u16; 576],
    pub band_noise: [f32; 22],
    pub band_left: [f32; 22],
    pub band_step: [f32; 22],
    pub d_empty: [f32; 22],
    pub band_max: [u16; 22],
    pub sf: [u8; 21],
    pub cand_mask: [u8; 21],
    pub gain: u8,
    pub scale: u8,
    pub preflag: u8,
    pub compress: u8,
    pub _pad: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PolishTask {
    pub shift: u32,
    pub empty_mask: u32,
    pub price: f32,
    pub up: f32,
    pub edges: [u32; 23],
    pub cur_exp: [i32; 22],
    pub best_j: [f32; 22],
    pub d_empty: [f32; 22],
    pub energy: [f32; 22],
    pub w_noise: [f32; 22],
    pub w_energy: [f32; 22],
    pub w_loss: [f32; 22],
    pub w_scale: [f32; 22],
    pub w_matter: [f32; 22],
    pub w_power: [f32; 22],
    pub sf: [u8; 21],
    pub cand_mask: [u8; 21],
    pub table: [u8; 22],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CbrGrTask {
    pub lowest: u32,
    pub floor: f32,
    pub _p0: u32,
    pub _p1: u32,
    pub d_empty: [f32; 22],
    pub r_empty: [f32; 22],
    pub width: [f32; 22],
    pub hi: [u32; 22],
    pub out_off: [u32; 22],
    pub n_steps: [u32; 22],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PolishOut {
    pub ix: [u16; 576],
    pub d_band: [f32; 22],
    pub changed_mask: u32,
    pub sf: [u8; 21],
    pub _pad: [u8; 3],
}

const _: () = assert!(core::mem::size_of::<VbrGrTask>() == 728);
const _: () = assert!(core::mem::size_of::<VbrGrOut>() == 1596);
const _: () = assert!(core::mem::size_of::<CbrGrTask>() == 544);
const _: () = assert!(core::mem::size_of::<PolishTask>() == 1052);
const _: () = assert!(core::mem::size_of::<PolishOut>() == 1268);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PsyPartDesc {
    pub lo: u32,
    pub hi: u32,
    pub flat_a: u32,
    pub flat_b: u32,
    pub tone_offset: f32,
    pub norm: f32,
    pub unmask: f32,
    pub side_trim: f32,
    pub long_to_short: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PsyBandDesc {
    pub full_lo: u32,
    pub full_hi: u32,
    pub e0_idx: u32,
    pub e1_idx: u32,
    pub e0_w: f32,
    pub e1_w: f32,
    pub width: f32,
    pub part_off: u32,
    pub part_len: u32,
    pub _p0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PsyBandPart {
    pub part_idx: u32,
    pub weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PsyUniforms {
    pub n_granules: u32,
    pub active: u32,
    pub np: u32,
    pub short_np: u32,
    pub flat_lo: f32,
    pub flat_slope: f32,
    pub noise_offset: f32,
    pub add_exp: f32,
    pub inv_add_exp: f32,
    pub post_decay: f32,
    pub pre_strength: f32,
    pub pre_limit: f32,
    pub ms_cap: f32,
    pub side_cap: f32,
    pub band_exp: f32,
    pub inv_band_exp: f32,
    pub smr_pivot: f32,
    pub smr_exp: f32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FbTables {
    pub window: [f32; 8 * 64],
    pub c4: [f32; 2],
    pub c8: [f32; 4],
    pub c16: [f32; 8],
    pub c32: [f32; 16],
    pub shape: [f32; 4 * 36],
    pub pre18: [f32; 9 * 2],
    pub post18: [f32; 9 * 2],
    pub w9: [f32; 4 * 2],
    pub short_tbl: [f32; 6 * 12],
    pub alias: [f32; 8 * 2],
}

extern "C" {
    fn velvet_apple_fft_inplace(re: *mut f32, im: *mut f32, log2n: i32);
    fn velvet_apple_spread_sgemm(masker: *const f32, spread: *const f32, out: *mut f32, rows: i32, np: i32);
    fn velvet_apple_resample_stereo(
        xl: *const f32, xr: *const f32, filt: *const f32,
        ol: *mut f32, or_: *mut f32,
        in_len: u32, filt_len: u32, count: u32,
        given: u32, start: u32, up: u32, down: u32, taps: u32,
    ) -> i32;
    fn velvet_apple_resample_mono(
        x: *const f32, filt: *const f32, o: *mut f32,
        in_len: u32, filt_len: u32, count: u32,
        given: u32, start: u32, up: u32, down: u32, taps: u32,
    ) -> i32;
    fn velvet_apple_psy_acquire(rows: u32, short_en_len: u32, out_pw: *mut *mut f32, out_sen: *mut *mut f32) -> i32;
    fn velvet_apple_psy_run(
        parts: *const PsyPartDesc,
        spread: *const f32,
        bands: *const PsyBandDesc,
        bparts: *const PsyBandPart,
        n_bparts: u32,
        loud_w: *const f32,
        u: *const PsyUniforms,
        out_energy: *mut *const f32,
        out_allowed: *mut *const f32,
        out_loud: *mut *const f32,
    ) -> i32;
    fn velvet_apple_subbands_mdct_begin(
        pcm_ch0: *const f32,
        pcm_ch1: *const f32,
        pcm_stride: u32,
        tb: *const FbTables,
        blocks: *const u8,
        n_gr: u32,
        n_out_gr: u32,
        channels: u32,
        max_long: u32,
        max_short: u32,
    ) -> *mut c_void;
    fn velvet_apple_subbands_mdct_wait(handle: *mut c_void) -> *const f32;
    fn velvet_apple_eval_acquire(
        slot: u32,
        n_granules: u32,
        n_tasks: u32,
        n_vbr: u32,
        n_cbr: u32,
        out_ax: *mut *mut f32,
        out_tasks: *mut *mut BandTask,
        out_vtasks: *mut *mut VbrGrTask,
        out_ctasks: *mut *mut CbrGrTask,
    ) -> i32;
    fn velvet_apple_eval_begin(
        slot: u32,
        n_granules: u32,
        n_tasks: u32,
        max_steps: u32,
        total_out: u32,
        n_vbr: u32,
        n_cbr: u32,
        cbr_prices: *const f32,
        pow43: *const f32,
        step_tbl: *const f32,
        inv_tbl: *const f32,
        pack_w: *const u64,
    ) -> *mut c_void;
    fn velvet_apple_eval_wait(
        slot: u32,
        handle: *mut c_void,
        out_root: *mut *const f32,
        out_dr: *mut *const f32,
        out_vbr: *mut *const VbrGrOut,
        out_cest: *mut *const f32,
    ) -> i32;
    fn velvet_apple_polish_acquire(
        slot: u32,
        n_granules: u32,
        out_ax: *mut *mut f32,
        out_tasks: *mut *mut PolishTask,
    ) -> i32;
    fn velvet_apple_polish_begin(
        slot: u32,
        n_granules: u32,
        pow43: *const f32,
        step_tbl: *const f32,
        inv_tbl: *const f32,
        pack_w: *const u64,
        len_sign: *const u8,
    ) -> *mut c_void;
    fn velvet_apple_polish_wait(slot: u32, handle: *mut c_void) -> *const PolishOut;
}

#[inline]
pub fn fft_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two() && (16..=4096).contains(&n));
    let log2n = n.trailing_zeros() as i32;
    unsafe { velvet_apple_fft_inplace(re.as_mut_ptr(), im.as_mut_ptr(), log2n) };
}

#[inline]
pub fn spread_sgemm(masker: &[f32], spread: &[f32], out: &mut [f32], rows: usize, np: usize) {
    debug_assert!(masker.len() >= rows * np);
    debug_assert!(spread.len() >= np * np);
    debug_assert!(out.len() >= rows * np);
    unsafe { velvet_apple_spread_sgemm(masker.as_ptr(), spread.as_ptr(), out.as_mut_ptr(), rows as i32, np as i32) };
}

#[allow(clippy::too_many_arguments)]
pub fn resample_stereo(
    xl: &[f32], xr: &[f32], filt: &[f32], ol: &mut [f32], or_: &mut [f32],
    given: usize, start: usize, up: usize, down: usize, taps: usize,
) -> bool {
    let count = ol.len();
    debug_assert_eq!(count, or_.len());
    debug_assert_eq!(xl.len(), xr.len());
    unsafe {
        velvet_apple_resample_stereo(
            xl.as_ptr(), xr.as_ptr(), filt.as_ptr(), ol.as_mut_ptr(), or_.as_mut_ptr(),
            xl.len() as u32, filt.len() as u32, count as u32,
            given as u32, start as u32, up as u32, down as u32, taps as u32,
        ) != 0
    }
}

#[allow(clippy::too_many_arguments)]
pub fn resample_mono(
    x: &[f32], filt: &[f32], o: &mut [f32],
    given: usize, start: usize, up: usize, down: usize, taps: usize,
) -> bool {
    let count = o.len();
    unsafe {
        velvet_apple_resample_mono(
            x.as_ptr(), filt.as_ptr(), o.as_mut_ptr(),
            x.len() as u32, filt.len() as u32, count as u32,
            given as u32, start as u32, up as u32, down as u32, taps as u32,
        ) != 0
    }
}

/// RAII zero-copy Metal staging handle for batched long psychoacoustics.
pub struct PsyStage {
    _guard: MutexGuard<'static, ()>,
    n_granules: usize,
    rows: usize,
    pw_ptr: *mut f32,
    sen_ptr: *mut f32,
    sen_len: usize,
}

impl PsyStage {
    pub fn acquire(n_granules: usize, active: usize, short_en_len: usize) -> Option<Self> {
        let guard = PSY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rows = n_granules * active;
        let mut pw_ptr: *mut f32 = core::ptr::null_mut();
        let mut sen_ptr: *mut f32 = core::ptr::null_mut();
        let ok = unsafe { velvet_apple_psy_acquire(rows as u32, short_en_len as u32, &mut pw_ptr, &mut sen_ptr) };
        if ok == 0 || pw_ptr.is_null() || sen_ptr.is_null() {
            return None;
        }
        Some(PsyStage { _guard: guard, n_granules, rows, pw_ptr, sen_ptr, sen_len: short_en_len })
    }

    pub fn buffers_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        unsafe {
            (
                core::slice::from_raw_parts_mut(self.pw_ptr, self.rows * 1025),
                core::slice::from_raw_parts_mut(self.sen_ptr, self.sen_len),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run<'a>(
        &'a mut self,
        parts: &[PsyPartDesc],
        spread: &[f32],
        bands: &[PsyBandDesc; 22],
        bparts: &[PsyBandPart],
        loud_w: &[f32],
        u: &PsyUniforms,
    ) -> Option<(&'a [f32], &'a [f32], &'a [f32])> {
        let mut energy_ptr: *const f32 = core::ptr::null();
        let mut allowed_ptr: *const f32 = core::ptr::null();
        let mut loud_ptr: *const f32 = core::ptr::null();
        let ok = unsafe {
            velvet_apple_psy_run(
                parts.as_ptr(),
                spread.as_ptr(),
                bands.as_ptr(),
                bparts.as_ptr(),
                bparts.len() as u32,
                loud_w.as_ptr(),
                u as *const PsyUniforms,
                &mut energy_ptr,
                &mut allowed_ptr,
                &mut loud_ptr,
            )
        };
        if ok == 0 {
            return None;
        }
        unsafe {
            Some((
                core::slice::from_raw_parts(energy_ptr, self.rows * 22),
                core::slice::from_raw_parts(allowed_ptr, self.rows * 22),
                core::slice::from_raw_parts(loud_ptr, self.n_granules),
            ))
        }
    }
}

/// Handle to an in-flight asynchronous Metal subbands + MDCT dispatch.
pub struct PendingSubbands {
    _guard: MutexGuard<'static, ()>,
    handle: *mut c_void,
    out_floats: usize,
}

impl PendingSubbands {
    /// Wait for GPU completion and read `lines_out` directly from Metal shared memory (zero copy).
    pub fn wait_with<R>(mut self, consume: impl FnOnce(&[f32]) -> R) -> R {
        let h = core::mem::replace(&mut self.handle, core::ptr::null_mut());
        let ptr = unsafe { velvet_apple_subbands_mdct_wait(h) };
        let slice = unsafe { core::slice::from_raw_parts(ptr, self.out_floats) };
        consume(slice)
    }
}

impl Drop for PendingSubbands {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let h = core::mem::replace(&mut self.handle, core::ptr::null_mut());
            unsafe {
                let _ = velvet_apple_subbands_mdct_wait(h);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn subbands_mdct_begin(
    pcm_ch0: &[f32],
    pcm_ch1: Option<&[f32]>,
    tb: &FbTables,
    blocks: &[u8],
    n_gr: usize,
    n_out_gr: usize,
    max_long: usize,
    max_short: usize,
) -> Option<PendingSubbands> {
    let guard = FB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let channels = if pcm_ch1.is_some() { 2 } else { 1 };
    let ch1_ptr = pcm_ch1.map_or(core::ptr::null(), |s| s.as_ptr());
    let handle = unsafe {
        velvet_apple_subbands_mdct_begin(
            pcm_ch0.as_ptr(),
            ch1_ptr,
            pcm_ch0.len() as u32,
            tb as *const FbTables,
            blocks.as_ptr(),
            n_gr as u32,
            n_out_gr as u32,
            channels as u32,
            max_long as u32,
            max_short as u32,
        )
    };
    if handle.is_null() {
        return None;
    }
    Some(PendingSubbands { _guard: guard, handle, out_floats: n_out_gr * channels * 576 })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn subbands_mdct(
    pcm_ch0: &[f32],
    pcm_ch1: Option<&[f32]>,
    tb: &FbTables,
    blocks: &[u8],
    n_gr: usize,
    n_out_gr: usize,
    max_long: usize,
    max_short: usize,
    lines_out: &mut [f32],
) -> bool {
    let Some(p) = subbands_mdct_begin(pcm_ch0, pcm_ch1, tb, blocks, n_gr, n_out_gr, max_long, max_short) else {
        return false;
    };
    p.wait_with(|s| lines_out.copy_from_slice(s));
    true
}

/// Handle to an in-flight asynchronous Metal eval_curves + VBR/CBR pass.
pub struct PendingEval {
    _guard: MutexGuard<'static, ()>,
    slot: u32,
    handle: *mut c_void,
    n_granules: usize,
    total_out: usize,
    n_vbr: usize,
    n_cbr: usize,
}

impl PendingEval {
    pub fn wait_with<R>(mut self, consume: impl FnOnce(&[f32], &[f32], &[VbrGrOut], &[f32]) -> R) -> R {
        let h = core::mem::replace(&mut self.handle, core::ptr::null_mut());
        let mut rt_ptr: *const f32 = core::ptr::null();
        let mut dr_ptr: *const f32 = core::ptr::null();
        let mut vo_ptr: *const VbrGrOut = core::ptr::null();
        let mut ce_ptr: *const f32 = core::ptr::null();
        let ok = unsafe { velvet_apple_eval_wait(self.slot, h, &mut rt_ptr, &mut dr_ptr, &mut vo_ptr, &mut ce_ptr) };
        debug_assert!(ok != 0);
        unsafe {
            consume(
                core::slice::from_raw_parts(rt_ptr, self.n_granules * 576),
                core::slice::from_raw_parts(dr_ptr, self.total_out * 2),
                core::slice::from_raw_parts(vo_ptr, self.n_vbr),
                core::slice::from_raw_parts(ce_ptr, self.n_cbr * 42 * 2),
            )
        }
    }
}

impl Drop for PendingEval {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let h = core::mem::replace(&mut self.handle, core::ptr::null_mut());
            unsafe {
                let _ = velvet_apple_eval_wait(self.slot, h, core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut());
            }
        }
    }
}

/// RAII zero-copy Metal staging handle for double-buffered async curve evaluation + VBR/CBR passes.
pub struct EvalStage {
    guard: MutexGuard<'static, ()>,
    slot: u32,
    n_granules: usize,
    n_tasks_cap: usize,
    n_vbr_cap: usize,
    n_cbr_cap: usize,
    ax_ptr: *mut f32,
    tk_ptr: *mut BandTask,
    vt_ptr: *mut VbrGrTask,
    ct_ptr: *mut CbrGrTask,
}

impl EvalStage {
    pub fn acquire(slot: usize, n_granules: usize, n_tasks_cap: usize, n_vbr_cap: usize, n_cbr_cap: usize) -> Option<Self> {
        let slot = slot & 1;
        let guard = EVAL_LOCK[slot].lock().unwrap_or_else(|e| e.into_inner());
        let mut ax_ptr: *mut f32 = core::ptr::null_mut();
        let mut tk_ptr: *mut BandTask = core::ptr::null_mut();
        let mut vt_ptr: *mut VbrGrTask = core::ptr::null_mut();
        let mut ct_ptr: *mut CbrGrTask = core::ptr::null_mut();
        let ok = unsafe {
            velvet_apple_eval_acquire(
                slot as u32,
                n_granules as u32,
                n_tasks_cap as u32,
                n_vbr_cap as u32,
                n_cbr_cap as u32,
                &mut ax_ptr,
                &mut tk_ptr,
                &mut vt_ptr,
                &mut ct_ptr,
            )
        };
        if ok == 0 || ax_ptr.is_null() {
            return None;
        }
        Some(EvalStage {
            guard,
            slot: slot as u32,
            n_granules,
            n_tasks_cap,
            n_vbr_cap,
            n_cbr_cap,
            ax_ptr,
            tk_ptr,
            vt_ptr,
            ct_ptr,
        })
    }

    pub fn buffers_mut(&mut self) -> (&mut [f32], &mut [BandTask], &mut [VbrGrTask], &mut [CbrGrTask]) {
        unsafe {
            (
                core::slice::from_raw_parts_mut(self.ax_ptr, self.n_granules * 576),
                core::slice::from_raw_parts_mut(self.tk_ptr, self.n_tasks_cap),
                core::slice::from_raw_parts_mut(self.vt_ptr, self.n_vbr_cap),
                core::slice::from_raw_parts_mut(self.ct_ptr, self.n_cbr_cap),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        self,
        n_tasks: usize,
        max_steps: usize,
        total_out: usize,
        n_vbr: usize,
        n_cbr: usize,
        cbr_prices: Option<&[f32; 42]>,
        pow43: &[f32; 16384],
        step_tbl: &[f32; 512],
        inv_tbl: &[f32; 512],
        pack_w: &[[u64; 256]; 4],
    ) -> Option<PendingEval> {
        let cp_ptr = cbr_prices.map_or(core::ptr::null(), |p| p.as_ptr());
        let handle = unsafe {
            velvet_apple_eval_begin(
                self.slot,
                self.n_granules as u32,
                n_tasks as u32,
                max_steps as u32,
                total_out as u32,
                n_vbr as u32,
                n_cbr as u32,
                cp_ptr,
                pow43.as_ptr(),
                step_tbl.as_ptr(),
                inv_tbl.as_ptr(),
                pack_w.as_ptr() as *const u64,
            )
        };
        if handle.is_null() {
            return None;
        }
        Some(PendingEval {
            _guard: self.guard,
            slot: self.slot,
            handle,
            n_granules: self.n_granules,
            total_out,
            n_vbr,
            n_cbr,
        })
    }
}

/// Handle to an in-flight asynchronous Metal GPU polish dispatch.
pub struct PendingPolish {
    _guard: MutexGuard<'static, ()>,
    slot: u32,
    handle: *mut c_void,
    n_granules: usize,
}

impl PendingPolish {
    pub fn wait_with<R>(mut self, consume: impl FnOnce(&[PolishOut]) -> R) -> R {
        let h = core::mem::replace(&mut self.handle, core::ptr::null_mut());
        let ptr = unsafe { velvet_apple_polish_wait(self.slot, h) };
        let slice = unsafe { core::slice::from_raw_parts(ptr, self.n_granules) };
        consume(slice)
    }
}

impl Drop for PendingPolish {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let h = core::mem::replace(&mut self.handle, core::ptr::null_mut());
            unsafe {
                let _ = velvet_apple_polish_wait(self.slot, h);
            }
        }
    }
}

/// RAII zero-copy Metal staging handle for double-buffered async parallel polish.
pub struct PolishStage {
    guard: MutexGuard<'static, ()>,
    slot: u32,
    n_granules: usize,
    ax_ptr: *mut f32,
    tk_ptr: *mut PolishTask,
}

impl PolishStage {
    pub fn acquire(slot: usize, n_granules: usize) -> Option<Self> {
        let slot = slot & 1;
        let guard = POLISH_LOCK[slot].lock().unwrap_or_else(|e| e.into_inner());
        let mut ax_ptr: *mut f32 = core::ptr::null_mut();
        let mut tk_ptr: *mut PolishTask = core::ptr::null_mut();
        let ok = unsafe { velvet_apple_polish_acquire(slot as u32, n_granules as u32, &mut ax_ptr, &mut tk_ptr) };
        if ok == 0 || ax_ptr.is_null() || tk_ptr.is_null() {
            return None;
        }
        Some(PolishStage { guard, slot: slot as u32, n_granules, ax_ptr, tk_ptr })
    }

    pub fn buffers_mut(&mut self) -> (&mut [f32], &mut [PolishTask]) {
        unsafe {
            (
                core::slice::from_raw_parts_mut(self.ax_ptr, self.n_granules * 576),
                core::slice::from_raw_parts_mut(self.tk_ptr, self.n_granules),
            )
        }
    }

    pub fn begin(
        self,
        pow43: &[f32; 16384],
        step_tbl: &[f32; 512],
        inv_tbl: &[f32; 512],
        pack_w: &[[u64; 256]; 4],
        len_sign: &[[u8; 256]; 18],
    ) -> Option<PendingPolish> {
        let handle = unsafe {
            velvet_apple_polish_begin(
                self.slot,
                self.n_granules as u32,
                pow43.as_ptr(),
                step_tbl.as_ptr(),
                inv_tbl.as_ptr(),
                pack_w.as_ptr() as *const u64,
                len_sign.as_ptr() as *const u8,
            )
        };
        if handle.is_null() {
            return None;
        }
        Some(PendingPolish { _guard: self.guard, slot: self.slot, handle, n_granules: self.n_granules })
    }
}
