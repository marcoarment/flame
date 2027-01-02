//! Velvet MP3 is an MPEG-1, MPEG-2 and MPEG-2.5 Layer III encoder.
//!
//! ```
//! use velvet::{Encoder, Mode, Settings, Tag};
//!
//! let samples = vec![0f32; 2 * 44100]; // left and right in turn, with a full scale of 1
//!
//! let mut tag = Tag::new();
//! tag.text("TIT2", "Silence")?;
//! let mut file = tag.bytes(1000)?;
//! let start = file.len();
//!
//! let settings = Settings { mode: Mode::Cbr(128), ..Default::default() };
//! let mut encoder = Encoder::new(44100, 2, &settings)?;
//! encoder.push_interleaved(&samples, &mut file)?; // as often as needed
//! let end = encoder.finish(&mut file); // ends the stream: more input is an error from here on
//! // the length, seek points, and what to cut for gapless playback
//! file[start..start + end.header.len()].copy_from_slice(&end.header);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(all(feature = "apple", target_vendor = "apple"))]
mod apple;
mod bits;
mod encoder;
mod fft;
mod filterbank;
mod huffman;
mod info;
mod math;
mod model;
mod params;
mod quant;
mod resample;
mod spectrum;
mod tables;
mod tag;

pub use encoder::{encode, part_header, Emphasis, Encoder, Error, Mode, Options, Part, Settings, Stats, Stereo, Summary, DELAY};
pub use resample::RATES as INPUT_RATES;
pub use tag::{Chapter, Tag, TagError};
