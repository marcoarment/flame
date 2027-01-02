//! Tunable constants of the model and of the distortion measure.

macro_rules! params {
    ($(#[$about:meta])* $struct:ident from $variable:literal: $($(#[$doc:meta])* $name:ident = $value:expr;)*) => {
        $(#[$about])*
        #[derive(Clone, Debug)]
        pub struct $struct { $($(#[$doc])* pub $name: f32,)* }

        impl $struct {
            /// The values for MPEG-1.
            fn mpeg1() -> Self {
                $struct { $($name: $value,)* }
            }

            #[cfg(not(feature = "tune"))]
            fn tuned(self) -> Self {
                self
            }

            #[cfg(feature = "tune")]
            fn tuned(mut self) -> Self {
                for item in std::env::var($variable).unwrap_or_default().split(',').filter(|i| !i.is_empty()) {
                    let (name, value) = item.split_once('=').expect("name=value");
                    let value = value.parse().expect("number");
                    match name { $(stringify!($name) => self.$name = value,)* _ => panic!("{}: {name}", $variable) }
                }
                self
            }

            /// The values for an index of a sample rate: 0 to 2 are MPEG-1, 3 to 5 MPEG-2, 6 to 8 MPEG-2.5.
            pub fn for_rate(rate: usize) -> Self {
                let mut p = Self::mpeg1();
                match rate / 3 {
                    0 => {}
                    1 => p.set_mpeg2(),
                    _ => p.set_mpeg25(),
                }
                p.tuned()
            }
        }

        impl Default for $struct {
            fn default() -> Self {
                Self::for_rate(0)
            }
        }
    };
}

params! {
    /// The model.
    Params from "PSY_PARAMS":

    /// Length of the Hann window of the long analysis, in samples.
    long_window = 1632.0;
    /// Signal-to-mask ratio of a tonal masker at 0 Bark, and its growth per Bark (dB).
    tone_offset = 20.0;
    tone_slope = -0.6038;
    /// Signal-to-mask ratio of a noise masker (dB).
    noise_offset = 3.859;
    /// Spectral flatness (dB below 0) at which a region starts to count as tonal, and at which it is fully tonal.
    flat_lo = 3.285;
    flat_hi = 18.41;
    /// Half width of the region over which flatness is measured (Bark).
    flat_width = 0.2;
    /// Spreading slopes towards higher and lower frequencies (dB per Bark).
    spread_up = 25.01;
    spread_down = 23.87;
    /// Exponent of the addition of maskers (1 adds powers).
    add_exp = 0.8022;
    /// How much of the gain of the spreading function is normalised away (0..1).
    spread_norm = 1.036;
    /// Strength of the reduction of long thresholds for quiet moments within the window, and its limit (dB).
    pre_strength = 0.2881;
    pre_limit = 14.29;
    /// Decay of forward masking between short windows 192 samples apart (dB).
    post_decay = 6.859;
    /// Decay of masking from one short window to the next, and back to the one before (dB).
    short_post = 8.0;
    short_pre = 14.0;
    /// The same as `pre_strength` for short windows, against the windows beside them.
    short_strength = 0.3;
    /// Exponent of the mean of threshold densities within a scalefactor band.
    band_exp = -0.9165;
    /// Rise of the high-passed envelope that counts as an attack (dB), and the lowest level it needs (dB re full scale).
    attack_rise = 13.86;
    attack_floor = -66.07;
    /// Ratio of the mean to the geometric mean of that envelope that counts as a series of pulses (dB).
    pulse = 10.0;
    /// Shift of the region whose attacks make a granule short (samples).
    attack_shift = 95.92;
    /// Binaural masking level difference at low frequencies (dB) and the frequency by which it has gone (Bark).
    bmld = 6.195;
    bmld_end = 11.44;
    /// Limit of the M and S thresholds relative to the smaller of those of L and R (dB).
    ms_cap = 2.319;
    /// The same for S alone, on top of `ms_cap`.
    side_cap = 0.4109;
    /// Trim of the S threshold below about 10 Bark and above about 18 Bark (dB).
    side_trim_lo = 0.001898;
    side_trim_hi = 1.318;
    /// Exponent applied to threshold / energy of each band: below 1, bands are treated more alike.
    smr_exp = 0.9493;
    /// Signal-to-mask ratio (dB) that `smr_exp` leaves unchanged.
    smr_pivot = 14.42;
    /// Loudness (dB) at and above which the threshold in quiet is nominal, slope below, release (dB per frame).
    quiet_level = -5.476;
    quiet_slope = 0.2493;
    quiet_release = 0.2017;
    /// Threshold trims in dB at 1, 5, 9, 11, 13, 15, 17, 19, 21 and 23 Bark.
    trim0 = -5.465;
    trim1 = -8.641;
    trim2 = -7.265;
    trim3 = -6.009;
    trim4 = -5.179;
    trim5 = -5.491;
    trim6 = -3.705;
    trim7 = -2.064;
    trim8 = -1.959;
    trim9 = 3.368;
    /// What a halving of the bitrate below 128 kbps in stereo adds (`low`), and a doubling above it (`high`), to
    /// `pre_strength`, `attack_rise`, `smr_exp`, both side trims, the trims up to 5 Bark, and those at 15 Bark and above.
    pre_low = 0.0;
    pre_high = 0.0;
    rise_low = 0.1098;
    rise_high = 0.0;
    smr_low = -0.002429;
    smr_high = 0.0;
    side_low = 0.453;
    side_high = -2.0;
    bass_low = -1.967;
    bass_high = 0.0;
    treble_low = -0.02193;
    treble_high = 0.1698;
}

params! {
    /// How distortion is measured, and how the quantizer searches.
    Shape from "ENC_PARAMS":

    /// Cost of a band whose energy is lost completely.
    loss = 2.824;
    /// How the cost of a loss falls with the bitrate: exponent of the bits per line.
    scarce = 0.7902;
    /// Exponent of the band width in the weight of a band; 0 counts all bands alike.
    width = 0.4807;
    /// Exponent of noise / allowed noise.
    power = 0.7052;
    /// Energy / allowed noise at which half of the cost of a loss applies.
    gate = 0.397;
    /// Level of the threshold in quiet (dB).
    hush = -3.86;
    /// Levels above the likely one for which both stereo modes are kept if their costs are close: part of the cost.
    decide = 0.0;
    /// Distortion per line, in prices of the finest level, that needs no finer step.
    refine = 0.5;
    /// Rounding of the values in the curves.
    round = 0.40;
    /// Rounding of the values before single ones are lowered.
    up = 0.405;
    /// Exponent of the energy of a band, relative to that of the time around it, in its weight.
    surge = 0.144;
    /// Frames over which that energy is averaged.
    span = 16.0;
    /// What a halving of the bitrate adds below the reference.
    power_low = 0.2351;
    width_low = 0.2625;
    hush_low = 1.022;
    surge_low = -0.004109;
    /// What a doubling of the bitrate adds above the reference.
    power_high = 0.05848;
    width_high = 0.02065;
    hush_high = -0.7025;
    surge_high = 0.04309;
    fade_high = 0.03;
    /// Exponent of the bits per line in `loss` above the reference.
    plenty = -0.3886;
    /// Price of a bit in VBR; 0 follows the quality.
    vbr = 0.0;
    /// Factor on the price for frames of short blocks: they need more than others for the same impression.
    vbr_short = 0.25;
    /// How fast the prices of the levels fall as the bits per line grow: exponent.
    ladder = 2.399;
    /// Lines above this frequency are dropped; 0 follows the bitrate.
    lowpass = 0.0;
    /// Factor on the curve of cutoff frequencies.
    pass = 1.004;
    /// What a halving of the bitrate adds to that factor.
    pass_low = 0.002486;
    /// How the cost of a loss changes from the lowest band to the highest: exponent of 2.
    loss_tilt = -0.003412;
    /// Exponent of 2 on the cost of a loss in the side channel.
    loss_side = -1.442;
    /// Exponent of 2 on the weight of noise in short blocks.
    brief = 0.8;
    /// Extra exponent of the surge in short blocks.
    surge_short = 0.2;
    /// Bits by which the curves may be wrong about a better scalefactor.
    spare_band = 12.0;
    /// How the exponent of the noise changes from the lowest band to the highest.
    power_tilt = 0.08822;
    /// Weight of noise that follows the share of the band in the loudness of its granule: exponent.
    mix = -0.03798;
    /// Exponent of the energy of a band, relative to the greatest in its granule, in the weight of its noise.
    fade = 0.01286;
    /// The same for the cost of a loss.
    loss_fade = -0.003356;
    /// Both stereo modes are coded in full if their expected costs differ by less than this part.
    both = 0.0;
    /// What a doubling of the bitrate above the reference adds to `up`.
    up_high = 0.03;
    /// Share of the energy of a diffuse band of zeros and ones up to which zeros may become ones; 0 leaves them.
    lift = 1.0;
    /// Least magnitude of a line that may become a one, as a part of the step.
    lift_least = 0.3;
    /// Frequency (Hz) from which bands may be lifted, and from which ones are removed only by the exact distortion.
    lift_from = 2500.0;
    /// Evenness of a band, (sum of magnitudes)^2 / (lines * energy), from which it counts as diffuse: 1 / lines for
    /// a single peak, 0.64 for noise.
    lift_even = 0.35;
    /// MPEG-2 and MPEG-2.5: cutoff as a part of half the sample rate, at one bit per line, and what a doubling adds.
    cut = 2.0;
    cut_slope = 0.0;
    /// Bits per line in stereo that are worth one in mono.
    cut_stereo = 1.4;
}

impl Params {
    fn set_mpeg2(&mut self) {
        self.long_window = 1516.0;
        self.tone_offset = 16.3;
        self.tone_slope = -0.429;
        self.noise_offset = 2.2;
        self.flat_lo = 2.99;
        self.flat_hi = 21.89;
        self.flat_width = 0.28;
        self.spread_up = 26.4;
        self.spread_down = 25.6;
        self.add_exp = 0.758;
        self.spread_norm = 1.159;
        self.pre_strength = 0.407;
        self.pre_limit = 16.6;
        self.post_decay = 7.32;
        self.short_post = 7.22;
        self.short_pre = 12.1;
        self.short_strength = 0.374;
        self.band_exp = -0.64;
        self.attack_rise = 13.51;
        self.attack_floor = -61.2;
        self.pulse = 7.66;
        self.attack_shift = 167.0;
        self.bmld = 4.0;
        self.bmld_end = 13.58;
        self.ms_cap = 2.44;
        self.side_cap = 0.45;
        self.side_trim_lo = 1.3;
        self.side_trim_hi = 2.77;
        self.smr_exp = 0.996;
        self.smr_pivot = 13.36;
        self.quiet_level = -7.8;
        self.quiet_slope = 0.12;
        self.trim0 = -10.73;
        self.trim1 = -8.47;
        self.trim2 = -6.05;
        self.trim3 = -5.64;
        self.trim4 = -5.24;
        self.trim5 = -4.51;
        self.trim6 = -2.96;
        self.trim7 = -1.32;
        self.trim8 = -0.8;
        self.rise_low = 0.08;
        self.smr_low = 0.0;
        self.side_low = 2.11;
        self.bass_low = -2.1;
        self.treble_low = 0.03;
    }
    fn set_mpeg25(&mut self) {
        self.long_window = 1556.0;
        self.tone_offset = 14.61;
        self.tone_slope = -0.45;
        self.noise_offset = 4.55;
        self.flat_lo = 2.79;
        self.flat_hi = 23.51;
        self.flat_width = 0.249;
        self.spread_up = 24.0;
        self.spread_down = 20.4;
        self.add_exp = 0.756;
        self.spread_norm = 1.13;
        self.pre_strength = 0.437;
        self.pre_limit = 17.8;
        self.post_decay = 9.95;
        self.short_post = 7.79;
        self.short_pre = 10.0;
        self.short_strength = 0.389;
        self.band_exp = -0.59;
        self.attack_rise = 13.35;
        self.attack_floor = -62.5;
        self.pulse = 5.76;
        self.attack_shift = 186.0;
        self.bmld = 3.88;
        self.bmld_end = 13.18;
        self.ms_cap = 1.66;
        self.side_cap = -0.05;
        self.side_trim_lo = 1.85;
        self.side_trim_hi = 2.52;
        self.smr_exp = 0.968;
        self.smr_pivot = 14.61;
        self.quiet_level = -4.6;
        self.quiet_slope = 0.08;
        self.trim0 = -10.61;
        self.trim1 = -8.36;
        self.trim2 = -6.03;
        self.trim3 = -5.46;
        self.trim4 = -4.59;
        self.trim5 = -4.46;
        self.trim6 = -2.58;
        self.trim7 = -1.35;
        self.trim8 = -1.24;
        self.rise_low = -0.03;
        self.smr_low = -0.025;
        self.side_low = 1.75;
        self.bass_low = -2.35;
        self.treble_low = 0.26;
    }
}

impl Shape {
    fn set_mpeg2(&mut self) {
        self.loss = 2.43;
        self.scarce = 0.918;
        self.width = 0.391;
        self.power = 0.786;
        self.gate = 0.639;
        self.hush = 1.25;
        self.round = 0.4049;
        self.up = 0.3871;
        self.surge = 0.136;
        self.span = 16.2;
        self.power_low = 0.216;
        self.width_low = 0.338;
        self.hush_low = 1.25;
        self.plenty = -0.236;
        self.power_high = 0.109;
        self.width_high = -0.018;
        self.loss_tilt = 0.28;
        self.loss_side = -2.04;
        self.brief = 0.416;
        self.surge_short = 0.253;
        self.power_tilt = 0.154;
        self.mix = -0.069;
        self.fade = 0.0472;
        self.loss_fade = -0.0267;
        self.lift = 1.276;
        self.lift_least = 0.283;
        self.lift_from = 2479.0;
        self.lift_even = 0.271;
        self.cut = 0.916;
        self.cut_slope = 0.6;
        self.cut_stereo = 1.639;
    }
    fn set_mpeg25(&mut self) {
        self.loss = 2.72;
        self.scarce = 0.825;
        self.width = 0.574;
        self.power = 0.807;
        self.gate = 0.729;
        self.hush = 4.38;
        self.round = 0.3666;
        self.up = 0.3807;
        self.surge = 0.129;
        self.span = 14.8;
        self.power_low = 0.195;
        self.width_low = 0.345;
        self.hush_low = 0.95;
        self.plenty = -0.063;
        self.power_high = 0.144;
        self.width_high = 0.044;
        self.loss_tilt = 0.55;
        self.loss_side = -2.16;
        self.brief = 0.311;
        self.surge_short = 0.051;
        self.power_tilt = 0.12;
        self.mix = -0.071;
        self.fade = 0.0434;
        self.loss_fade = -0.02;
        self.lift = 1.109;
        self.lift_least = 0.289;
        self.lift_from = 2004.0;
        self.lift_even = 0.242;
        self.cut = 0.962;
        self.cut_slope = 0.59;
        self.cut_stereo = 1.846;
    }
}

impl Params {
    /// Adapt to a bitrate, given as doublings from the reference.
    pub fn at(mut self, doublings: f32) -> Self {
        let (low, high) = (-doublings.min(0.0), doublings.max(0.0));
        let by = |l: f32, h: f32| low * l + high * h;
        self.pre_strength = (self.pre_strength + by(self.pre_low, self.pre_high)).max(0.0);
        self.attack_rise = (self.attack_rise + by(self.rise_low, self.rise_high)).max(4.0);
        self.smr_exp = (self.smr_exp + by(self.smr_low, self.smr_high)).clamp(0.3, 1.6);
        let side = by(self.side_low, self.side_high);
        self.side_trim_lo += side;
        self.side_trim_hi += side;
        let bass = by(self.bass_low, self.bass_high);
        self.trim0 += bass;
        self.trim1 += bass;
        let treble = by(self.treble_low, self.treble_high);
        for t in [&mut self.trim5, &mut self.trim6, &mut self.trim7, &mut self.trim8, &mut self.trim9] {
            *t += treble;
        }
        self
    }
}
