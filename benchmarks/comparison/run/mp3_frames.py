"""Check all frames of an MPEG-1 Layer III CBR benchmark encode."""

RATES = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)


def validate_mp3(dest, rate, sr, channels, samples):
    data = dest.read_bytes()
    offset = 0
    if data.startswith(b"ID3"):
        # Compressor writes a leading ID3v2 tag with a synchsafe size.
        assert data[3] in (2, 3, 4) and not data[5] & 16, dest
        for byte in data[6:10]:
            assert byte < 128, dest
            offset = offset * 128 + byte
        offset += 10
    assert offset < len(data), dest
    frames = 0
    while offset < len(data):
        header = int.from_bytes(data[offset : offset + 4], "big")
        assert header >> 17 == 0x7FFD, dest
        assert ((header >> 6) & 3 == 3) == (channels == 1), dest
        assert (header >> 12) & 15 == RATES.index(rate) + 1, dest
        assert (header >> 10) & 3 == (44100, 48000).index(sr), dest
        offset += 144000 * rate // sr + ((header >> 9) & 1)
        frames += 1
    assert offset == len(data), dest
    # The complete file should contain only a few extra frames for
    # encoder delay and padding, even without a gapless playback tag.
    assert 0 <= frames * 1152 - samples < 4 * 1152, dest
