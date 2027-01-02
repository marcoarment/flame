//! Most-significant-bit-first bit writer.

use alloc::vec::Vec;

#[derive(Default)]
pub struct BitWriter {
    pub bytes: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    #[inline]
    pub fn with_capacity(bytes: usize) -> Self {
        BitWriter { bytes: Vec::with_capacity(bytes), acc: 0, n: 0 }
    }

    #[inline(always)]
    pub fn put(&mut self, value: u32, bits: u32) {
        debug_assert!(bits <= 32 && (bits == 32 || value >> bits == 0));
        self.acc = (self.acc << bits) | value as u64;
        self.n += bits;
        if self.n >= 32 {
            self.n -= 32;
            let word = (self.acc >> self.n) as u32;
            self.bytes.extend_from_slice(&word.to_be_bytes());
        }
    }

    #[inline(always)]
    pub fn state(&self) -> (u64, u32) {
        (self.acc, self.n)
    }

    #[inline(always)]
    pub fn set_state(&mut self, acc: u64, n: u32) {
        self.acc = acc;
        self.n = n;
    }

    pub fn len(&self) -> usize {
        self.bytes.len() * 8 + self.n as usize
    }

    pub fn align(&mut self) {
        while self.n >= 8 {
            self.n -= 8;
            self.bytes.push((self.acc >> self.n) as u8);
        }
        if self.n > 0 {
            let rem = 8 - self.n;
            self.bytes.push(((self.acc << rem) & 0xff) as u8);
            self.n = 0;
        }
    }
}
