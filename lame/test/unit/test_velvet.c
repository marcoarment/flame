/**
 * @file
 * @brief Tests of the Velvet encoder behind LAME's API. They use public functions only.
 *
 * What the caller passes as buffer must never change the stream: not its size, nor the size of the pieces of input.
 * So most tests compare a stream with the one of a single call with a large buffer. Run them under AddressSanitizer
 * as well.
 */
#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>

#include <cmocka.h>

#include "test_unused.h"
#include "test_report.h"
#include "lame.h"

#ifndef M_PI
# define M_PI 3.14159265358979323846
#endif

#define SECONDS 9
#define MOST (SECONDS * 48000)
#define CAP (2 * 1024 * 1024)

static short left[MOST], right[MOST];

/** @brief One set of settings. */
struct setup {
    int     rate_in, rate_out, channels;
    vbr_mode vbr;
    int     kbps;               /* or the quality of VBR */
    int     tag;
    int     live;               /* 0: also without a limit for the flush */
};

static const struct setup setups[] = {
    {44100, 0, 2, vbr_off, 128, 1, 1},
    {44100, 0, 2, vbr_off, 320, 0, 0},
    {48000, 0, 1, vbr_off, 64, 1, 1},
    {44100, 0, 2, vbr_mtrh, 2, 1, 1},
    {32000, 0, 2, vbr_abr, 150, 1, 1},
    {22050, 22050, 1, vbr_off, 48, 1, 1},
    {24000, 24000, 2, vbr_mtrh, 4, 0, 1},
    {8000, 8000, 1, vbr_off, 16, 1, 1},
    {48000, 44100, 2, vbr_off, 192, 1, 1},
    {37800, 44100, 2, vbr_off, 128, 1, 1},
    {44100, 22050, 1, vbr_abr, 40, 1, 1}
};
#define SETUPS (sizeof setups / sizeof setups[0])

static unsigned
next(unsigned *s)
{
    *s = *s * 1103515245u + 12345u;
    return *s >> 16 & 0x7fff;
}

static void
make_signal(void)
{
    unsigned s = 1;
    int     i;
    for (i = 0; i < MOST; i++) {
        double const t = i / 44100.0;
        double const loud = .5 + .5 * sin(2 * M_PI * 1.3 * t);
        double const v = loud * (9000 * sin(2 * M_PI * 330 * t) + 4000 * sin(2 * M_PI * 2210 * t));
        left[i] = (short) (v + (int) next(&s) / 20);
        right[i] = (short) (.6 * v + (int) next(&s) / 10 - 1500);
    }
}

static lame_t
make(struct setup const *c)
{
    lame_t const gf = lame_init();

    assert_non_null(gf);
    assert_int_equal(lame_set_errorf(gf, report_capture), 0);
    assert_int_equal(lame_set_in_samplerate(gf, c->rate_in), 0);
    assert_int_equal(lame_set_out_samplerate(gf, c->rate_out), 0);
    assert_int_equal(lame_set_num_channels(gf, c->channels), 0);
    assert_int_equal(lame_set_VBR(gf, c->vbr), 0);
    if (c->vbr == vbr_off)
        assert_int_equal(lame_set_brate(gf, c->kbps), 0);
    else if (c->vbr == vbr_abr)
        assert_int_equal(lame_set_VBR_mean_bitrate_kbps(gf, c->kbps), 0);
    else
        assert_int_equal(lame_set_VBR_quality(gf, (float) c->kbps), 0);
    assert_int_equal(lame_set_bWriteVbrTag(gf, c->tag), 0);
    assert_int_equal(lame_set_flame_option(gf, "velvet", 1), 0);
    assert_int_equal(lame_set_flame_option(gf, "live", c->live), 0);
    if (!c->live)
        assert_int_equal(lame_set_flame_option(gf, "max_flush", 0), 0);
    assert_int_equal(lame_set_flame_option(gf, "flush_partial", 0), 0);
    return gf;
}

static lame_t
start(struct setup const *c)
{
    lame_t const gf = make(c);
    assert_int_equal(lame_init_params(gf), 0);
    return gf;
}

/** @brief Encodes @p n samples in one call each, and returns the size. */
static int
encode_plain(struct setup const *c, int n, unsigned char *out)
{
    lame_t const gf = start(c);
    int     used = 0, r;

    if (n > 0)
        used = lame_encode_buffer(gf, left, right, n, out, CAP);
    assert_true(used >= 0);
    r = lame_encode_flush(gf, out + used, CAP - used);
    assert_true(r >= 0);
    assert_int_equal(lame_encode_flush(gf, out, 7200), 0);
    assert_int_equal(lame_close(gf), 0);
    return used + r;
}

/** @brief Size of the frame at @p f, which has to be one. */
static int
frame_size(unsigned char const *f)
{
    int const version = f[1] >> 3 & 3;  /* 3: MPEG-1, 2: MPEG-2, 0: MPEG-2.5 */
    int const row = version == 3 ? 1 : 0;
    int const rate = lame_get_samplerate(version == 3 ? 1 : version == 2 ? 0 : 2, f[2] >> 2 & 3);

    assert_int_equal(f[0], 0xff);
    assert_int_equal(f[1] & 0xe6, 0xe2);
    assert_true(rate > 0);
    return (version == 3 ? 144000 : 72000) * lame_get_bitrate(row, f[2] >> 4) / rate + (f[2] >> 1 & 1);
}

static int
count_frames(unsigned char const *p, int n)
{
    int     frames = 0;
    while (n > 0) {
        int const k = frame_size(p);
        assert_true(k <= n);
        p += k;
        n -= k;
        frames++;
    }
    return frames;
}

static int
begins_at(unsigned char const *f)
{
    int const at = (f[1] & 1) ? 4 : 6;
    return (f[1] >> 3 & 3) == 3 ? f[at] << 1 | f[at + 1] >> 7 : f[at];
}

/** @brief Small output buffers and odd pieces of input give the same stream. */
static void
test_buffers_and_pieces(LAME_UNUSED void **state)
{
    unsigned char *const want = malloc(CAP), *const got = malloc(CAP);
    static const int rooms[] = { 1, 100, 1441, 7200, 0 };
    size_t  c, k;

    for (c = 0; c < SETUPS; c++) {
        int const n = 3 * setups[c].rate_in + 77;
        int const size = encode_plain(&setups[c], n, want);
        for (k = 0; k < sizeof rooms / sizeof rooms[0]; k++) {
            unsigned s = (unsigned) (c * 10 + k);
            lame_t const gf = start(&setups[c]);
            int     at = 0, used = 0, r;
            while (at < n) {
                int     piece = (int) next(&s) % (next(&s) % 4 ? 2000 : 9000);
                if (piece > n - at)
                    piece = n - at;
                /* with a size of 0, what LAME documents has to be enough */
                unsigned char *const room = malloc(rooms[k] ? (size_t) rooms[k] : (size_t) (1.25 * piece * 6 + 7200));
                r = lame_encode_buffer(gf, left + at, right + at, piece, room, rooms[k]);
                assert_true(r >= 0);
                assert_true(rooms[k] == 0 || r <= rooms[k]);
                memcpy(got + used, room, (size_t) r);
                used += r;
                free(room);
                at += piece;
            }
            report_reset();
            r = lame_encode_flush(gf, got + used, 1);
            assert_int_equal(r, -1);
            assert_true(report_calls > 0);
            r = lame_encode_flush(gf, got + used, 50);
            assert_int_equal(r, -1);
            r = lame_encode_flush(gf, got + used, k % 2 ? 0 : CAP - used);
            assert_true(r > 0);
            used += r;
            assert_int_equal(used, size);
            assert_memory_equal(got, want, (size_t) size);
            assert_int_equal(lame_close(gf), 0);
        }
    }
    free(want);
    free(got);
}

/** @brief The size that lame.h names holds every flush. */
static void
test_flush_buffer_size(LAME_UNUSED void **state)
{
    unsigned char *const big = malloc(CAP);
    int     live, kbps, rate;

    for (live = 0; live < 2; live++) {
        for (kbps = 128; kbps <= 320; kbps += 192) {
            for (rate = 32000; rate <= 48000; rate += 16000) {
                struct setup const c = { rate, 0, 2, vbr_off, kbps, 1, live };
                unsigned char *const end = malloc(LAME_FLAME_FLUSH_BUFFER_SIZE);
                lame_t const gf = start(&c);
                int     r;
                assert_true(lame_encode_buffer(gf, left, right, 8 * rate, big, CAP) > 0);
                r = lame_encode_flush(gf, end, LAME_FLAME_FLUSH_BUFFER_SIZE);
                assert_true(r > 0);
                lame_close(gf);
                free(end);
            }
        }
    }
    free(big);
}

/** @brief By default, buffers of the sizes that LAME documents are enough with all settings. */
static void
test_documented_sizes(LAME_UNUSED void **state)
{
    static const int rates[][2] = { /* of the input and output */
        {32000, 0}, {44100, 0}, {48000, 0}, {16000, 16000}, {22050, 22050}, {24000, 24000}, {8000, 8000}, {11025, 11025},
        {12000, 12000}, {48000, 44100}, {44100, 32000}, {44100, 48000}, {37800, 44100}, {50000, 32000}, {44100, 8000},
        {7350, 8000}
    };
    static const vbr_mode modes[] = { vbr_off, vbr_abr, vbr_mtrh };
    unsigned char *const big = malloc(CAP);
    size_t  i, m, t;
    int     k;

    for (i = 0; i < sizeof rates / sizeof rates[0]; i++) {
        int const in = rates[i][0], out = rates[i][1] ? rates[i][1] : in;
        for (m = 0; m < 3; m++) {
            for (k = 1; k <= 14; k++) {
                for (t = 0; t < 4; t++) {
                    lame_t const gf = lame_init();
                    int const n = (int) (t * 1151 * 7 + (size_t) k * 977) + (t == 3 ? 2 * in : 0);
                    int     at = 0, r;
                    if (m == 2 && k > 10)
                        continue;
                    assert_int_equal(lame_set_errorf(gf, report_capture), 0);
                    assert_int_equal(lame_set_in_samplerate(gf, in), 0);
                    assert_int_equal(lame_set_out_samplerate(gf, out), 0);
                    assert_int_equal(lame_set_VBR(gf, modes[m]), 0);
                    assert_int_equal(lame_set_VBR_q(gf, k - 1 < 9 ? k - 1 : 9), 0);
                    assert_int_equal(lame_set_brate(gf, lame_get_bitrate(out >= 32000, k)), 0);
                    assert_int_equal(lame_set_VBR_mean_bitrate_kbps(gf, lame_get_bitrate(out >= 32000, k)), 0);
                    if (t & 1) {
                        id3tag_init(gf);
                        id3tag_set_title(gf, "title");
                    }
                    assert_int_equal(lame_init_params(gf), 0);
                    while (at < n) {
                        int const piece = n - at < 1152 ? n - at : 1152;
                        int const room = (int) (1.25 * piece * (out > in ? (double) out / in : 1)) + 7200;
                        r = lame_encode_buffer(gf, left + at, right + at, piece, big, room);
                        assert_true(r >= 0);
                        at += piece;
                    }
                    /* the largest frames of MPEG-1 at 32 kHz leave no room for an ID3v1 tag, nor do some of 2.5 */
                    r = lame_encode_flush(gf, big, 7200 + ((t & 1) && lame_get_brate(gf) >= 144 ? 128 : 0));
                    if (r <= 0)
                        fail_msg("%d -> %d Hz, mode %d, step %d, %d samples: %s", in, out, (int) m, k, n, report_text);
                    lame_close(gf);
                }
            }
        }
    }
    free(big);
}

/** @brief Without an output rate, a low input rate is kept, and no rate is raised. */
static void
test_automatic_rate(LAME_UNUSED void **state)
{
    static const int rates[] = { 7350, 8000, 11025, 12000, 15000, 16000, 22050, 24000, 30000, 32000, 37800, 44100, 48000, 96000 };
    size_t  i;
    int     mode, k;

    for (i = 0; i < sizeof rates / sizeof rates[0]; i++)
        for (mode = 0; mode < 3; mode++)
            for (k = 32; k <= 320; k *= 2) {
                lame_t const gf = lame_init();
                int     out;
                assert_int_equal(lame_set_in_samplerate(gf, rates[i]), 0);
                assert_int_equal(lame_set_VBR(gf, mode == 0 ? vbr_off : mode == 1 ? vbr_abr : vbr_mtrh), 0);
                assert_int_equal(lame_set_brate(gf, k), 0);
                assert_int_equal(lame_set_VBR_mean_bitrate_kbps(gf, k), 0);
                assert_int_equal(lame_init_params(gf), 0);
                out = lame_get_out_samplerate(gf);
                assert_true(out <= rates[i] || rates[i] < 8000);
                if (rates[i] >= 8000 && rates[i] <= 24000 && rates[i] != 15000)
                    assert_int_equal(out, rates[i]);
                lame_close(gf);
            }
}

/** @brief The limit for the flush can be changed, and one that is too small is refused. */
static void
test_max_flush(LAME_UNUSED void **state)
{
    unsigned char *const out = malloc(CAP);
    struct setup const c = { 44100, 0, 2, vbr_off, 128, 1, 1 };
    lame_t  gf = make(&c);
    int     used;

    assert_int_equal(lame_set_flame_option(gf, "max_flush", -1), -1);
    assert_int_equal(lame_set_flame_option(gf, "max_flush", 500), 0);
    assert_int_equal(lame_init_params(gf), -1);
    assert_int_equal(lame_set_flame_option(gf, "max_flush", 4000), 0);
    assert_int_equal(lame_init_params(gf), 0);
    used = lame_encode_buffer(gf, left, right, 200000, out, CAP);
    assert_true(used > 0);
    assert_true(lame_encode_flush(gf, out, 4000) > 0);
    lame_close(gf);
    free(out);
}

/** @brief With "flush_partial", calls with a small buffer get everything piece by piece. */
static void
test_partial_flush(LAME_UNUSED void **state)
{
    unsigned char *const want = malloc(CAP), *const got = malloc(CAP);
    int const n = 100000;
    int const size = encode_plain(&setups[0], n, want);
    lame_t  gf = make(&setups[0]);
    int     used, r;

    assert_int_equal(lame_set_flame_option(gf, "flush_partial", 1), 0);
    assert_int_equal(lame_init_params(gf), 0);
    used = lame_encode_buffer(gf, left, right, n, got, CAP);
    while ((r = lame_encode_flush(gf, got + used, 3000)) > 0) {
        assert_true(r <= 3000);
        used += r;
    }
    assert_int_equal(r, 0);
    assert_int_equal(used, size);
    assert_memory_equal(got, want, (size_t) size);
    report_reset();
    lame_close(gf);
    assert_int_equal(report_calls, 0);

    /* whoever does not ask for the rest hears of it */
    gf = make(&setups[0]);
    assert_int_equal(lame_set_flame_option(gf, "flush_partial", 1), 0);
    assert_int_equal(lame_init_params(gf), 0);
    assert_true(lame_encode_buffer(gf, left, right, n, got, CAP) >= 0);
    assert_int_equal(lame_encode_flush(gf, got, 3000), 3000);
    report_reset();
    lame_close(gf);
    assert_true(report_calls > 0);
    free(want);
    free(got);
}

/** @brief All functions that take samples give the same stream for the same sound. */
static void
test_sample_formats(LAME_UNUSED void **state)
{
    enum { N = 50000, PIECE = 1777, FORMATS = 12 };
    unsigned char *const want = malloc(CAP), *const got = malloc(CAP);
    void   *const l = malloc(PIECE * 8), *const r = malloc(PIECE * 8), *const both = malloc(PIECE * 16);
    int const size = encode_plain(&setups[0], N, want);
    int     f;

    for (f = 0; f < FORMATS; f++) {
        lame_t const gf = start(&setups[0]);
        int     at, used = 0, k = -1, i;
        for (at = 0; at < N; at += PIECE) {
            int const n = N - at < PIECE ? N - at : PIECE;
            unsigned char *const o = got + used;
            int const room = CAP - used;
            short const *const a = left + at, *const b = right + at;
#define FILL(type, scale) \
            for (i = 0; i < n; i++) { \
                ((type *) l)[i] = (type) (a[i] * (scale)); \
                ((type *) r)[i] = (type) (b[i] * (scale)); \
                ((type *) both)[2 * i] = (type) (a[i] * (scale)); \
                ((type *) both)[2 * i + 1] = (type) (b[i] * (scale)); \
            }
            switch (f) {
            case 0:
                k = lame_encode_buffer(gf, a, b, n, o, room);
                break;
            case 1:
                FILL(short, 1)
                k = lame_encode_buffer_interleaved(gf, both, n, o, room);
                break;
            case 2:
                FILL(float, 1)
                k = lame_encode_buffer_float(gf, l, r, n, o, room);
                break;
            case 3:
                FILL(float, 1 / 32768.)
                k = lame_encode_buffer_ieee_float(gf, l, r, n, o, room);
                break;
            case 4:
                FILL(float, 1 / 32768.)
                k = lame_encode_buffer_interleaved_ieee_float(gf, both, n, o, room);
                break;
            case 5:
                FILL(double, 1 / 32768.)
                k = lame_encode_buffer_ieee_double(gf, l, r, n, o, room);
                break;
            case 6:
                FILL(double, 1 / 32768.)
                k = lame_encode_buffer_interleaved_ieee_double(gf, both, n, o, room);
                break;
            case 7:
                FILL(long, 1)
                k = lame_encode_buffer_long(gf, l, r, n, o, room);
                break;
            case 8:
                FILL(long, (double) (1ul << (8 * sizeof(long) - 16)))
                k = lame_encode_buffer_long2(gf, l, r, n, o, room);
                break;
            case 9:
                FILL(int, 65536.)
                k = lame_encode_buffer_int(gf, l, r, n, o, room);
                break;
            case 10:
                FILL(int, 65536.)
                k = lame_encode_buffer_interleaved_int(gf, both, n, o, room);
                break;
            default:
                k = lame_encode_buffer(gf, a, b, n, o, room);
                break;
            }
            assert_true(k >= 0);
            used += k;
        }
        k = lame_encode_flush(gf, got + used, CAP - used);
        assert_true(k >= 0);
        used += k;
        if (used != size || memcmp(want, got, (size_t) size) != 0)
            fail_msg("sample format %d gives another stream", f);
        lame_close(gf);
    }
    free(l);
    free(r);
    free(both);
    free(want);
    free(got);
}

/** @brief Closing is possible at any time. */
static void
test_early_close(LAME_UNUSED void **state)
{
    unsigned char *const out = malloc(CAP);
    size_t  c;
    int     n;

    for (c = 0; c < SETUPS; c++) {
        lame_t  gf = lame_init();
        lame_close(gf);
        gf = make(&setups[c]);
        lame_close(gf);
        gf = start(&setups[c]);
        lame_close(gf);
        for (n = 1; n < 300000; n *= 23) {
            gf = start(&setups[c]);
            assert_true(lame_encode_buffer(gf, left, right, n, out, n % 2 ? 100 : CAP) >= 0);
            lame_close(gf);
        }
        gf = start(&setups[c]);
        assert_true(lame_encode_buffer(gf, left, right, 100000, out, CAP) >= 0);
        assert_int_equal(lame_encode_flush(gf, out, 10), -1);
        lame_close(gf);
    }
    free(out);
}

struct job {
    size_t  setup;
    unsigned char *out;
    int     size, n;
};

static void *
run_job(void *p)
{
    struct job *const j = p;
    j->size = encode_plain(&setups[j->setup], j->n, j->out);
    return NULL;
}

/** @brief Encoders do not disturb each other, in one thread or in many. */
static void
test_several_encoders(LAME_UNUSED void **state)
{
    enum { JOBS = 2 * SETUPS, N = 70000, PIECE = 5000 };
    struct job jobs[JOBS];
    pthread_t threads[JOBS];
    unsigned char *want[SETUPS];
    int     size[SETUPS], used[SETUPS], at;
    lame_t  gf[SETUPS];
    size_t  i;

    for (i = 0; i < SETUPS; i++) {
        want[i] = malloc(CAP);
        size[i] = encode_plain(&setups[i], N, want[i]);
    }
    for (i = 0; i < JOBS; i++) {
        jobs[i].setup = i % SETUPS;
        jobs[i].n = N;
        jobs[i].out = malloc(CAP);
        assert_int_equal(pthread_create(&threads[i], NULL, run_job, &jobs[i]), 0);
    }
    for (i = 0; i < JOBS; i++) {
        assert_int_equal(pthread_join(threads[i], NULL), 0);
        assert_int_equal(jobs[i].size, size[i % SETUPS]);
        assert_memory_equal(jobs[i].out, want[i % SETUPS], (size_t) jobs[i].size);
    }
    for (i = 0; i < SETUPS; i++) {
        gf[i] = start(&setups[i]);
        used[i] = 0;
    }
    for (at = 0; at < N; at += PIECE)
        for (i = 0; i < SETUPS; i++) {
            int const k = lame_encode_buffer(gf[i], left + at, right + at, PIECE, jobs[i].out + used[i], CAP - used[i]);
            assert_true(k >= 0);
            used[i] += k;
        }
    for (i = 0; i < SETUPS; i++) {
        int const k = lame_encode_flush(gf[i], jobs[i].out + used[i], CAP - used[i]);
        assert_int_equal(used[i] + k, size[i]);
        assert_memory_equal(jobs[i].out, want[i], (size_t) size[i]);
        lame_close(gf[i]);
        free(want[i]);
    }
    for (i = 0; i < JOBS; i++)
        free(jobs[i].out);
}

/** @brief Wrong calls get an error and do no damage. */
static void
test_wrong_calls(LAME_UNUSED void **state)
{
    unsigned char out[7200];
    struct setup const good = setups[0];
    static const struct {
        int     in, rate, channels, kbps;
    } bad[] = {
        {0, 0, 2, 128}, {-5, 0, 2, 128}, {44100, 44000, 2, 128}, {100, 48000, 1, 64}
    };
    lame_t  gf;
    size_t  i;

    assert_int_equal(lame_init_params(NULL), -1);
    assert_true(lame_encode_buffer(NULL, left, right, 10, out, sizeof out) < 0);
    assert_true(lame_encode_flush(NULL, out, sizeof out) < 0);
    assert_true(lame_encode_flush_nogap(NULL, out, sizeof out) < 0);
    assert_int_equal(lame_get_lametag_frame(NULL, out, sizeof out), 0);
    lame_close(NULL);

    gf = make(&good);           /* without lame_init_params() */
    assert_true(lame_encode_buffer(gf, left, right, 10, out, sizeof out) < 0);
    assert_true(lame_encode_flush(gf, out, sizeof out) < 0);
    assert_int_equal(lame_get_lametag_frame(gf, out, sizeof out), 0);
    assert_int_equal(lame_init_params(gf), 0);
    assert_int_equal(lame_init_params(gf), -1); /* twice */
    assert_true(lame_encode_buffer(gf, NULL, NULL, 10, out, sizeof out) <= 0);
    assert_true(lame_encode_buffer(gf, left, NULL, 10, out, sizeof out) <= 0);
    assert_true(lame_encode_buffer(gf, left, right, -1, out, sizeof out) < 0);
    assert_true(lame_encode_buffer(gf, left, right, 10, out, -1) <= 0);
    assert_true(lame_encode_buffer(gf, left, right, 0, NULL, 0) <= 0);
    assert_int_equal(lame_encode_flush(gf, NULL, 0), -1);
    assert_int_equal(lame_encode_flush(gf, NULL, 7200), -1);
    assert_int_equal(lame_encode_flush(gf, out, -7), -1);
    assert_true(lame_encode_flush(gf, out, sizeof out) > 0);
    assert_int_equal(lame_encode_flush(gf, out, sizeof out), 0);
    assert_int_equal(lame_encode_flush(gf, NULL, 0), 0);
    assert_int_equal(lame_set_flame_option(gf, "no such option", 1), -1);
    lame_close(gf);

    for (i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        struct setup c = good;
        int     refused;
        c.rate_in = bad[i].in;
        c.rate_out = bad[i].rate;
        c.channels = bad[i].channels;
        c.kbps = bad[i].kbps;
        gf = make(&good);
        (void) lame_set_in_samplerate(gf, c.rate_in);
        refused = lame_set_out_samplerate(gf, c.rate_out) != 0;
        (void) lame_set_num_channels(gf, c.channels);
        refused |= c.rate_in <= 0;
        if (!refused)           /* by the setter already */
            assert_int_equal(lame_init_params(gf), -1);
        assert_true(lame_encode_buffer(gf, left, right, 10, out, sizeof out) <= 0);
        lame_close(gf);
    }
    gf = make(&good);
    assert_int_equal(lame_set_free_format(gf, 1), 0);
    report_reset();
    assert_int_equal(lame_init_params(gf), -1);
    assert_true(report_calls > 0);
    lame_close(gf);
}

/** @brief The delay, the padding and the length in the tag describe every length of input. */
static void
test_lengths(LAME_UNUSED void **state)
{
    static const int lengths[] = { 0, 1, 2, 528, 575, 576, 577, 670, 671, 1151, 1152, 1153, 1822, 1823, 1824, 2303, 2304,
        40000, 41472, 100001
    };
    unsigned char *const out = malloc(CAP), *const again = malloc(CAP);
    size_t  c, k;

    for (c = 0; c < SETUPS; c++) {
        struct setup const *const s = &setups[c];
        for (k = 0; k < sizeof lengths / sizeof lengths[0]; k++) {
            int const n = lengths[k];
            lame_t const gf = start(s);
            int     used = 0, r, frames, i, hist[14], sum = 0;
            double const expect = ceil((double) n * lame_get_out_samplerate(gf) / s->rate_in);

            if (n)
                used = lame_encode_buffer(gf, left, right, n, out, CAP);
            r = lame_encode_flush(gf, out + used, CAP - used);
            assert_true(r > 0);
            used += r;
            frames = count_frames(out, used) - s->tag;
            assert_int_equal(lame_get_encoder_delay(gf), 1104);
            assert_int_equal(frames * lame_get_framesize(gf) - 1104 - lame_get_encoder_padding(gf), (int) expect);
            assert_int_equal(lame_get_frameNum(gf), frames);
            assert_int_equal(lame_get_mf_samples_to_encode(gf), 0);
            lame_bitrate_hist(gf, hist);
            for (i = 0; i < 14; i++)
                sum += hist[i];
            assert_int_equal(sum, frames);
            r = (int) lame_get_lametag_frame(gf, NULL, 0);
            assert_int_equal(r > 0, s->tag);
            if (r > 0) {
                unsigned char *const tag = malloc((size_t) r);
                assert_int_equal(r, frame_size(out));
                assert_int_equal(lame_get_lametag_frame(gf, tag, (size_t) r), r);
                assert_int_equal(frame_size(tag), r);
                free(tag);
            }
            lame_close(gf);
            r = encode_plain(s, n, again);
            assert_int_equal(r, used);
            assert_memory_equal(out, again, (size_t) used);
        }
    }
    free(out);
    free(again);
}

/** @brief The next stream of an instance is the same as that of a new one. */
static void
test_next_stream(LAME_UNUSED void **state)
{
    unsigned char *const want = malloc(CAP), *const got = malloc(CAP);
    size_t  c;

    for (c = 0; c < SETUPS; c++) {
        int const n = 60000;
        int const size = encode_plain(&setups[c], n, want);
        lame_t const gf = start(&setups[c]);
        int     round, used, r;
        assert_true(lame_encode_buffer(gf, right, left, 12345, got, CAP) >= 0);
        assert_true(lame_encode_flush(gf, got, CAP) > 0);
        for (round = 0; round < 2; round++) {
            assert_int_equal(lame_init_bitstream(gf), 0);
            used = lame_encode_buffer(gf, left, right, n, got, CAP);
            assert_true(used >= 0);
            r = lame_encode_flush(gf, got + used, CAP - used);
            assert_true(r >= 0);
            assert_int_equal(used + r, size);
            assert_memory_equal(got, want, (size_t) size);
        }
        lame_close(gf);
    }
    free(want);
    free(got);
}

/** @brief "reset_frame": that frame needs nothing from those before it, and none is missing. */
static void
test_reset_frame(LAME_UNUSED void **state)
{
    unsigned char *const out = malloc(CAP);
    static const int resets[] = { 2, 4, 6, 50 };
    size_t  c, k;

    for (c = 0; c < SETUPS; c++) {
        struct setup s = setups[c];
        s.tag = 0;
        for (k = 0; k < sizeof resets / sizeof resets[0]; k++) {
            /* an input rate that Velvet does not take is brought to the output rate before it */
            int const resamples = s.rate_out != 0 && s.rate_out != s.rate_in && s.rate_in != 37800;
            int     n, used, r, i;
            unsigned char const *f = out;
            lame_t  gf = make(&s);
            assert_int_equal(lame_set_flame_option(gf, "reset_frame", resets[k]), 0);
            r = lame_init_params(gf);
            lame_close(gf);
            assert_int_equal(r, resamples ? -1 : 0);
            if (resamples)
                continue;
            for (n = 100; n < 130000; n = 6 * n + 999) {
                int const plain = encode_plain(&s, n, out);
                int const frames = count_frames(out, plain);
                gf = make(&s);
                assert_int_equal(lame_set_flame_option(gf, "reset_frame", resets[k]), 0);
                assert_int_equal(lame_init_params(gf), 0);
                used = lame_encode_buffer(gf, left, right, n, out, CAP);
                assert_true(used >= 0);
                r = lame_encode_flush(gf, out + used, CAP - used);
                assert_true(r >= 0);
                used += r;
                assert_int_equal(count_frames(out, used), frames);
                if (resets[k] < frames) {
                    for (i = 0, f = out; i < resets[k]; i++)
                        f += frame_size(f);
                    assert_int_equal(begins_at(f), 0);
                }
                lame_close(gf);
            }
        }
    }
    free(out);
}

/** @brief Files cut with lame_encode_flush_nogap() make up one stream of valid frames, whatever their length. */
static void
test_nogap(LAME_UNUSED void **state)
{
    static const int pieces[] = { 30000, 1, 500, 70000, 1152, 2304, 0, 41000, 200000, 777 };
    unsigned char *const out = malloc(CAP);
    size_t  c, k;

    for (c = 0; c < SETUPS; c++) {
        struct setup s = setups[c];
        int const joins = s.rate_out == 0 || s.rate_out == s.rate_in || s.rate_in == 37800;
        lame_t  gf;
        int     at = 0, used = 0, r, total;

        s.tag = 0;
        gf = start(&s);
        for (k = 0; k < sizeof pieces / sizeof pieces[0]; k++) {
            int const last = k + 1 == sizeof pieces / sizeof pieces[0];
            int const from = used;
            r = lame_encode_buffer(gf, left + at, right + at, pieces[k], out + used, CAP - used);
            assert_true(r >= 0);
            used += r;
            at += pieces[k];
            r = (last ? lame_encode_flush : lame_encode_flush_nogap) (gf, out + used, CAP - used);
            assert_true(r >= 0);
            used += r;
            if (used > from && joins)
                assert_int_equal(begins_at(out + from), 0);
            (void) count_frames(out + from, used - from);       /* whole frames only */
            assert_int_equal(lame_init_bitstream(gf), 0);
        }
        total = count_frames(out, used);
        lame_close(gf);
        if (joins)
            assert_int_equal(total, count_frames(out, encode_plain(&s, at, out)));
    }
    free(out);
}

/** @brief Options that do not go together are refused, and bitrate limits work. */
static void
test_settings(LAME_UNUSED void **state)
{
    unsigned char *const out = malloc(CAP);
    struct setup c = setups[3];
    lame_t  gf;
    int     used, r, at;

    c.tag = 0;
    gf = make(&c);
    assert_int_equal(lame_set_VBR_min_bitrate_kbps(gf, 100), 0);        /* outwards: 96 */
    assert_int_equal(lame_set_VBR_max_bitrate_kbps(gf, 170), 0);        /* 192 */
    assert_int_equal(lame_init_params(gf), 0);
    assert_int_equal(lame_get_VBR_min_bitrate_kbps(gf), 96);
    assert_int_equal(lame_get_VBR_max_bitrate_kbps(gf), 192);
    used = lame_encode_buffer(gf, left, right, 200000, out, CAP);
    r = lame_encode_flush(gf, out + used, CAP - used);
    assert_true(used >= 0 && r >= 0);
    used += r;
    for (at = 0; at < used; at += frame_size(out + at)) {
        int const kbps = lame_get_bitrate(1, out[at + 2] >> 4);
        assert_true(kbps >= 96 && kbps <= 192);
    }
    lame_close(gf);

    gf = make(&setups[0]);
    assert_int_equal(lame_set_original(gf, 0), 0);
    assert_int_equal(lame_set_copyright(gf, 1), 0);
    assert_int_equal(lame_set_extension(gf, 1), 0);
    assert_int_equal(lame_set_error_protection(gf, 1), 0);
    assert_int_equal(lame_set_emphasis(gf, 1), 0);
    assert_int_equal(lame_init_params(gf), 0);
    used = lame_encode_buffer(gf, left, right, 9000, out, CAP);
    r = lame_encode_flush(gf, out + used, CAP - used);
    at = frame_size(out);
    assert_int_equal(out[at + 1] & 1, 0);       /* protected */
    assert_int_equal(out[at + 2] & 1, 1);       /* private */
    assert_int_equal(out[at + 3] & 15, 9);      /* copyright, a copy, 50/15 */
    lame_close(gf);
    free(out);
}

static int
group_setup(LAME_UNUSED void **state)
{
    make_signal();
    return 0;
}

int
main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_buffers_and_pieces),
        cmocka_unit_test(test_flush_buffer_size),
        cmocka_unit_test(test_documented_sizes),
        cmocka_unit_test(test_automatic_rate),
        cmocka_unit_test(test_max_flush),
        cmocka_unit_test(test_partial_flush),
        cmocka_unit_test(test_sample_formats),
        cmocka_unit_test(test_early_close),
        cmocka_unit_test(test_several_encoders),
        cmocka_unit_test(test_wrong_calls),
        cmocka_unit_test(test_lengths),
        cmocka_unit_test(test_next_stream),
        cmocka_unit_test(test_reset_frame),
        cmocka_unit_test(test_nogap),
        cmocka_unit_test(test_settings)
    };
    lame_t const gf = lame_init();
    int const there = gf != NULL && lame_set_flame_option(gf, "velvet", 1) == 0;

    (void) lame_close(gf);
    if (!there)
        return 77;              /* built without Velvet: skipped */
    return cmocka_run_group_tests(tests, group_setup, NULL);
}
