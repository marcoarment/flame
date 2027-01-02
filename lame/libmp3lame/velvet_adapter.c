/*
 * velvet_adapter.c: the Velvet MP3 encoder behind LAME's API.
 *
 * Written for FLAME (https://github.com/marcoarment/flame) in 2027.
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 *
 * Velvet MP3 itself, in ../velvet, is public domain (CC0-1.0 OR 0BSD).
 *
 * How it works:
 *  - va_init_params() turns LAME's settings into a velvet_config.
 *  - Velvet holds back many frames and then returns them at once. What it returns is split into frames here, counted
 *    for the statistics and the tag frame, and queued. Each call of the API hands out as much as fits the buffer of
 *    the caller.
 *  - Positions in the stream count "pairs", the 1152 samples that Velvet works in: one frame of MPEG-1, or two of
 *    MPEG-2 and 2.5.
 */
#ifdef HAVE_CONFIG_H
# include <config.h>
#endif

#ifdef HAVE_VELVET

#include "lame.h"
#include "machine.h"
#include "encoder.h"
#include "util.h"
#include "lame_global_flags.h"
#include "set_get.h"
#include "bitstream.h"
#include "VbrTag.h"
#include "tables.h"
#include "id3tag.h"
#include "gain_analysis.h"
#include "velvet_adapter.h"
#include "velvetmp3.h"

#define PAIR VELVET_PART_STEP
/* The first input sample is the one with this number in the output of a decoder that removes nothing. */
#define FIRST_SAMPLE 1633
/* What a decoder adds; by convention the delay in the tag leaves it out. */
#define DECODER_DELAY 529
#define DELAY (FIRST_SAMPLE - DECODER_DELAY)
/* Input that is kept so that va_flush_nogap() can cut the stream and a new part can listen to what came before. */
#define HISTORY (VELVET_PART_BEFORE + 3 * PAIR)
#define MAX_FRAME 1441
/* Groups of frames in the seek table. */
#define SEEK_GROUPS 65536

enum stage {
    OPEN,                       /* an encoder takes samples */
    CUT,                        /* after a flush without gap: the next part starts with the next samples */
    DONE                        /* after the last frame: the next samples start a new stream */
};

struct velvet_adapter {
    velvet_config config;
    int     flame_resamples;    /* the input rate is one that Velvet does not take */
    int     joins;              /* the stream can be made in parts: Velvet does not resample */
    int     pair_frames;        /* frames per pair */

    enum stage stage;
    velvet_encoder *head;       /* for "reset_frame": makes the frames before that one */
    uint64_t head_end;          /* in samples */
    velvet_encoder *encoder;
    uint64_t start;             /* the pair that `encoder` starts with */
    uint64_t samples;           /* taken by Velvet since the stream started */
    uint64_t input;             /* the same, before the resampler of FLAME */
    int     ending;             /* that resampler is being emptied */
    uint64_t position;          /* frames of the stream so far, also those before this file */
    uint64_t limit;             /* frames from this one on are dropped; 0: none */
    float  *history[2];         /* the last samples */
    size_t  history_size;

    unsigned char frame[MAX_FRAME]; /* an incomplete one */
    size_t  frame_size;

    unsigned char *queue;       /* for the caller */
    size_t  queue_start, queue_end, queue_room;
    int     flushed;            /* the caller has asked for everything */
    int     failed;             /* sticky error code */

    /* for the tag frame of the current file */
    int     continues;          /* the file goes on where the one before was cut */
    int     pure;               /* Velvet's own tag frame is right for it */
    uint32_t frames;
    uint64_t bytes;
    uint16_t crc;
    uint32_t *seek;             /* bytes of each group of frames */
    uint32_t seek_used, seek_stride;
    unsigned char blank[VELVET_HEADER_MAX]; /* the placeholder */
    size_t  blank_size;
    unsigned char final[VELVET_HEADER_MAX]; /* of Velvet */
    size_t  final_size;
};

typedef struct velvet_adapter adapter;


/* ---------------------------------------------------------------- output */

static int
fail(lame_internal_flags * gfc, int code, const char *what)
{
    if (!gfc->va->failed) {
        gfc->va->failed = code;
        ERRORF(gfc, "Error: %s\n", what);
    }
    return gfc->va->failed;
}

int
va_put(lame_internal_flags * gfc, unsigned char const *data, size_t size)
{
    adapter *const va = gfc->va;
    size_t const used = va->queue_end - va->queue_start;

    if (va->queue_room - va->queue_end < size) {
        if (va->queue_start > 0) {
            memmove(va->queue, va->queue + va->queue_start, used);
            va->queue_start = 0;
            va->queue_end = used;
        }
        if (va->queue_room - used < size) {
            size_t const room = 2 * (used + size) + 65536;
            unsigned char *const q = realloc(va->queue, room);
            if (q == NULL)
                return fail(gfc, LAME_NOMEM, "no memory for the encoded stream");
            va->queue = q;
            va->queue_room = room;
        }
    }
    memcpy(va->queue + va->queue_end, data, size);
    va->queue_end += size;
    return 0;
}

/* Hands out as much as fits, in order. */
static int
hand_out(adapter * va, unsigned char *buffer, size_t size)
{
    size_t  n = va->queue_end - va->queue_start;

    if (n == 0)
        return 0;
    if (buffer == NULL)
        return -1;
    if (n > size)
        n = size;
    if (n > INT_MAX)
        n = INT_MAX;
    memcpy(buffer, va->queue + va->queue_start, n);
    va->queue_start += n;
    return (int) n;
}

/* Sizes of the frames for the seek table: of each at first, then of groups of 2, 4, 8... */
static void
note_size(adapter * va, uint32_t size)
{
    uint32_t i;

    if (va->frames % va->seek_stride == 0) {
        if (va->seek_used == SEEK_GROUPS) {
            for (i = 0; i < SEEK_GROUPS / 2; i++)
                va->seek[i] = va->seek[2 * i] + va->seek[2 * i + 1];
            va->seek_used = SEEK_GROUPS / 2;
            va->seek_stride *= 2;
        }
        if (va->frames % va->seek_stride == 0)
            va->seek[va->seek_used++] = 0;
    }
    va->seek[va->seek_used - 1] += size;
}

static int
bits(unsigned char const *data, int *at, int n)
{
    int     v = 0;
    while (n-- > 0) {
        v = 2 * v + (data[*at >> 3] >> (7 - (*at & 7)) & 1);
        ++*at;
    }
    return v;
}

/* Counts a frame for the histograms. */
static void
count_frame(lame_internal_flags * gfc, unsigned char const *f)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    EncResult_t *const eov = &gfc->ov_enc;
    int const index = f[2] >> 4;
    int const mpeg1 = cfg->version == 1;
    int const channels = cfg->channels_out;
    int     at = 8 * ((f[1] & 1) ? 4 : 6);
    int     gr, ch;

    eov->bitrate_index = index;
    eov->padding = f[2] >> 1 & 1;
    eov->mode_ext = (f[3] >> 6) == 1 ? f[3] >> 4 & 3 : 0;
    eov->frame_number++;
    eov->bitrate_channelmode_hist[index][4]++;
    eov->bitrate_channelmode_hist[15][4]++;
    if (channels == 2) {
        eov->bitrate_channelmode_hist[index][eov->mode_ext]++;
        eov->bitrate_channelmode_hist[15][eov->mode_ext]++;
    }
    /* main_data_begin, private bits, and scfsi */
    at += mpeg1 ? 9 + (channels == 1 ? 5 : 3) + 4 * channels : 8 + channels;
    for (gr = 0; gr < cfg->mode_gr; gr++) {
        for (ch = 0; ch < channels; ch++) {
            int     block = 0, used;
            at += 12 + 9 + 8 + (mpeg1 ? 4 : 9);
            used = at;
            if (bits(f, &used, 1)) {
                block = bits(f, &used, 2);
                if (bits(f, &used, 1))
                    block = 4;
            }
            at += 1 + 22 + (mpeg1 ? 3 : 2);
            eov->bitrate_blocktype_hist[index][block]++;
            eov->bitrate_blocktype_hist[index][5]++;
            eov->bitrate_blocktype_hist[15][block]++;
            eov->bitrate_blocktype_hist[15][5]++;
        }
    }
}

/* Size of the frame that starts here, 0 if it is none. */
static size_t
frame_bytes(SessionConfig_t const *cfg, unsigned char const *f)
{
    int const table = cfg->samplerate_out < 16000 ? 2 : cfg->version;
    int     kbps;

    if (f[0] != 0xff || (f[1] & 0xe0) != 0xe0 || (f[2] >> 4) == 0 || (f[2] >> 4) == 15)
        return 0;
    kbps = bitrate_table[table][f[2] >> 4];
    if (kbps <= 0)
        kbps = bitrate_table[0][f[2] >> 4]; /* MPEG-2.5 above 64 kbps */
    return (size_t) ((cfg->version + 1) * 72000 * kbps / cfg->samplerate_out + (f[2] >> 1 & 1));
}

/* Takes what the encoder has returned. */
static int
take_output(lame_internal_flags * gfc, velvet_encoder const *e)
{
    adapter *const va = gfc->va;
    unsigned char const *data = velvet_output(e);
    size_t  left = velvet_output_size(e);

    while (left > 0) {
        size_t  size = 0, n;
        if (va->frame_size >= 4) {
            size = frame_bytes(&gfc->cfg, va->frame);
            if (size == 0 || size > MAX_FRAME)
                return fail(gfc, LAME_INTERNALERROR, "the encoder returned something other than MP3 frames");
        }
        n = (size ? size : 4) - va->frame_size;
        if (n > left)
            n = left;
        memcpy(va->frame + va->frame_size, data, n);
        va->frame_size += n;
        data += n;
        left -= n;
        if (size == 0 || va->frame_size < size)
            continue;
        va->frame_size = 0;
        if (va->limit == 0 || va->position < va->limit) {
            count_frame(gfc, va->frame);
            note_size(va, (uint32_t) size);
            va->frames++;
            va->bytes += size;
            UpdateMusicCRC(&va->crc, va->frame, (int) size);
            if (va_put(gfc, va->frame, size) < 0)
                return va->failed;
            if (do_gain_analysis(gfc, va->frame, (int) size) < 0)
                return fail(gfc, LAME_INTERNALERROR, "the ReplayGain analysis failed");
        }
        va->position++;
    }
    return 0;
}


/* ---------------------------------------------------------------- input */

static int
velvet_failed(lame_internal_flags * gfc, velvet_status status)
{
    return fail(gfc, LAME_INTERNALERROR, velvet_error_text(status));
}

static int
push(lame_internal_flags * gfc, velvet_encoder * e, float const *l, float const *r, size_t n)
{
    velvet_status const status = velvet_push(e, l, r, n);
    return status == VELVET_OK ? take_output(gfc, e) : velvet_failed(gfc, status);
}

/* Ends an encoder and frees it. */
static int
finish(lame_internal_flags * gfc, velvet_encoder ** e)
{
    velvet_status const status = velvet_finish(*e);
    int const rc = status == VELVET_OK ? take_output(gfc, *e) : velvet_failed(gfc, status);
    velvet_free(*e);
    *e = NULL;
    return rc;
}

/* Makes the encoder of a whole stream, whose first frame is left to va_start_file(). */
static velvet_encoder *
new_whole(adapter * va, velvet_status * status)
{
    velvet_encoder *const e = velvet_new(&va->config, status);
    if (e != NULL && (*status = velvet_push(e, NULL, NULL, 0)) != VELVET_OK) {
        velvet_free(e);
        return NULL;
    }
    return e;
}

/* Gets an encoder ready for the next samples. */
static int
open_encoder(lame_internal_flags * gfc)
{
    adapter *const va = gfc->va;
    velvet_status status = VELVET_OK;

    if (va->stage == OPEN)
        return 0;
    if (va->stage == CUT) {
        uint64_t const first = va->samples - va->history_size; /* position of the history */
        uint64_t const from = va->start * PAIR > VELVET_PART_BEFORE ? va->start * PAIR - VELVET_PART_BEFORE : 0;
        size_t const skip = (size_t) (from - first);

        va->encoder = velvet_new_part(&va->config, va->start * PAIR, VELVET_TO_THE_END, &status);
        if (va->encoder == NULL)
            return velvet_failed(gfc, status);
        va->stage = OPEN;
        return push(gfc, va->encoder, va->history[0] + skip, va->history[1] + skip, va->history_size - skip);
    }
    va->encoder = new_whole(va, &status);
    if (va->encoder == NULL)
        return velvet_failed(gfc, status);
    va->stage = OPEN;
    va->start = 0;
    va->samples = 0;
    va->position = 0;
    va->history_size = 0;
    va->pure = va->frames == 0;
    va->final_size = 0;
    return 0;
}

static void
remember(adapter * va, float const *const pcm[2], size_t n)
{
    int     ch;
    size_t const keep = n >= HISTORY ? 0 : va->history_size;

    for (ch = 0; ch < (int) va->config.channels; ch++) {
        float  *const h = va->history[ch];
        if (n >= HISTORY) {
            memcpy(h, pcm[ch] + n - HISTORY, HISTORY * sizeof(float));
        }
        else {
            if (keep + n > 2 * HISTORY)
                memmove(h, h + keep + n - HISTORY, (HISTORY - n) * sizeof(float));
            memcpy(h + (keep + n > 2 * HISTORY ? HISTORY - n : keep), pcm[ch], n * sizeof(float));
        }
    }
    va->history_size = (n >= HISTORY || keep + n > 2 * HISTORY) ? HISTORY : keep + n;
}

/* Encodes samples at the rate that Velvet was set up for, with a full scale of 1. */
static int
feed(lame_internal_flags * gfc, float const *l, float const *r, size_t n)
{
    adapter *const va = gfc->va;
    float const *pcm[2];
    int     rc = open_encoder(gfc);

    if (rc < 0 || n == 0)
        return rc;
    pcm[0] = l;
    pcm[1] = r;
    if (va->head != NULL) {
        uint64_t const most = va->head_end + VELVET_PART_AFTER - va->samples;
        size_t const part = n < most ? n : (size_t) most;
        rc = push(gfc, va->head, l, r, part);
        if (rc == 0 && part == most)
            rc = finish(gfc, &va->head);
        if (rc < 0)
            return rc;
    }
    rc = push(gfc, va->encoder, l, r, n);
    if (rc < 0)
        return rc;
    if (va->joins)
        remember(va, pcm, n);
    va->samples += n;
    return 0;
}

static void
to_full_scale_1(sample_t * x, int n)
{
    int     i;
    for (i = 0; i < n; i++)
        x[i] *= 1.0f / 32768.0f;
}

/* Brings samples to the output rate with LAME's resampler, which the ReplayGain analysis needs, and Velvet for an
   input rate that it does not take. */
static int
resample(lame_internal_flags * gfc, sample_t const *l, sample_t const *r, int n)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    sample_t out[2][1152];
    sample_t *to[2];
    sample_t const *from[2];

    to[0] = out[0];
    to[1] = out[1];
    from[0] = l;
    from[1] = r;
    while (n > 0) {
        int     n_in = 0, n_out = 0;
        if (fill_buffer(gfc, to, from, n, &n_in, &n_out) < 0)
            return fail(gfc, LAME_NOMEM, "no memory for the resampler");
        from[0] += n_in;
        from[1] += n_in;
        n -= n_in;
        if (gfc->va->ending) {
            uint64_t const end = (gfc->va->input * cfg->samplerate_out + cfg->samplerate_in - 1) / cfg->samplerate_in;
            uint64_t const left = end > gfc->va->samples ? end - gfc->va->samples : 0;
            if ((uint64_t) n_out > left)
                n_out = (int) left;
        }
        if (cfg->findReplayGain && !cfg->decode_on_the_fly
            && AnalyzeSamples(gfc->sv_rpg.rgdata, out[0], out[1], n_out, cfg->channels_out) == GAIN_ANALYSIS_ERROR)
            return fail(gfc, LAME_INTERNALERROR, "the ReplayGain analysis failed");
        if (gfc->va->flame_resamples) {
            to_full_scale_1(out[0], n_out);
            to_full_scale_1(out[1], n_out);
            if (feed(gfc, out[0], out[1], (size_t) n_out) < 0)
                return gfc->va->failed;
        }
    }
    return 0;
}

/* Turns the samples in the input buffers into queued frames. */
static int
encode(lame_internal_flags * gfc, int n)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    adapter *const va = gfc->va;
    sample_t *const l = gfc->sv_enc.in_buffer_0;
    sample_t *const r = gfc->sv_enc.in_buffer_1;
    int const analyse = cfg->findReplayGain && !cfg->decode_on_the_fly;

    if (va->flame_resamples || (analyse && isResamplingNecessary(cfg))) {
        if (va->flame_resamples)
            va->input += n;
        if (resample(gfc, l, r, n) < 0)
            return va->failed;
        if (va->flame_resamples)
            return 0;
    }
    else if (analyse && AnalyzeSamples(gfc->sv_rpg.rgdata, l, r, n, cfg->channels_out) == GAIN_ANALYSIS_ERROR) {
        return fail(gfc, LAME_INTERNALERROR, "the ReplayGain analysis failed");
    }
    to_full_scale_1(l, n);
    if (cfg->channels_out == 2)
        to_full_scale_1(r, n);
    return feed(gfc, l, r, (size_t) n);
}

int
va_encode(lame_internal_flags * gfc, int nsamples, unsigned char *mp3buf, int mp3buf_size)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    adapter *const va = gfc->va;
    size_t  size = mp3buf_size;

    if (va->failed)
        return va->failed;
    va->flushed = 0;
    gfc->ov_enc.encoder_padding = 0;
    if (encode(gfc, nsamples) < 0)
        return va->failed;
    if (mp3buf_size < 0)
        return va->queue_end > va->queue_start ? -1 : 0;
    if (mp3buf_size == 0) {
        /* The caller does not say how large its buffer is. The queue can hold several seconds, so never more than
           what lame.h states as the worst case. */
        double  ratio = (double) cfg->samplerate_out / cfg->samplerate_in;
        if (ratio < 1)
            ratio = 1;
        size = (size_t) (1.25 * ratio * nsamples) + 7200;
    }
    return hand_out(va, mp3buf, size);
}


/* ---------------------------------------------------------------- the end */

static unsigned int
get_be(unsigned char const *p, int n)
{
    unsigned int v = 0;
    while (n-- > 0)
        v = v << 8 | *p++;
    return v;
}

/* Where the fields of LAME start in a tag frame, and with `seek` whether there is a seek table before them. */
static size_t
tag_fields(SessionConfig_t const *cfg, unsigned char const *frame, int *seek)
{
    size_t const name = 4 + (cfg->version == 1 ? (cfg->channels_out == 1 ? 17 : 32) : (cfg->channels_out == 1 ? 9 : 17));
    int const flags = frame[name + 7];
    *seek = (flags & TOC_FLAG) != 0;
    if (flags == 0)
        return name + 8;        /* a placeholder */
    return name + 16 + (*seek ? 104 : 0);
}

/* Encodes everything that is left. */
static int
finish_stream(lame_internal_flags * gfc)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    adapter *const va = gfc->va;
    uint64_t pairs, end;

    if (va->flame_resamples && va->stage == OPEN) {
        /* push out what the resampler holds, and no more than the input is long */
        EncStateVar_t *const esv = &gfc->sv_enc;
        sample_t quiet[RESAMPLE_HELD_INPUT];
        int     rc, ch;
        memset(quiet, 0, sizeof(quiet));
        va->ending = 1;
        rc = resample(gfc, quiet, quiet, RESAMPLE_HELD_INPUT);
        va->ending = 0;
        va->input = 0;
        if (rc < 0)
            return rc;
        for (ch = 0; ch < 2; ch++) {
            if (esv->inbuf_old[ch] != NULL)
                memset(esv->inbuf_old[ch], 0, (RESAMPLE_FILTER_LENGTH + 1) * sizeof(sample_t));
            esv->itime[ch] = 0;
        }
    }
    if (open_encoder(gfc) < 0)
        return va->failed;
    pairs = (va->samples + FIRST_SAMPLE + 1 + PAIR - 1) / PAIR;
    if (va->head != NULL) {
        /* the input ends before the frame that the caller wants to start with, or shortly after */
        va->limit = pairs * va->pair_frames;
        if (finish(gfc, &va->head) < 0)
            return va->failed;
        va->position = Min(va->position, va->limit);
    }
    va->limit = 0;
    if (pairs > va->start) {
        velvet_status const status = velvet_finish(va->encoder);
        if (status != VELVET_OK)
            return velvet_failed(gfc, status);
        if (take_output(gfc, va->encoder) < 0)
            return va->failed;
    }
    end = va->position * (uint64_t) (PAIR / va->pair_frames);
    gfc->ov_enc.encoder_padding = end > va->samples + DELAY ? (int) Min(4095, end - va->samples - DELAY) : 0;
    if (velvet_header_size(va->encoder) > 0) {
        int     seek;
        size_t const at = tag_fields(cfg, velvet_header(va->encoder), &seek);
        gfc->ov_enc.encoder_padding = (int) (get_be(velvet_header(va->encoder) + at + 21, 3) & 0xfff);
        if (va->pure) {
            va->final_size = velvet_header_size(va->encoder);
            memcpy(va->final, velvet_header(va->encoder), va->final_size);
        }
    }
    velvet_free(va->encoder);
    va->encoder = NULL;
    va->stage = DONE;
    return 0;
}

/* Ends the file where the next part can start, and keeps the samples from there on for the next file. */
static int
cut_stream(lame_internal_flags * gfc)
{
    adapter *const va = gfc->va;
    uint64_t const whole = va->samples / PAIR;
    uint64_t const out = (va->position + va->pair_frames - 1) / va->pair_frames;
    uint64_t next = whole > 0 ? whole - 1 : 0; /* a part looks at one pair of input behind its end */

    /* an encoder that looks only a little ahead can have returned later ones already */
    if (next < out)
        next = out;
    if (va->stage != OPEN || next <= va->start)
        return 0;
    va->limit = next * va->pair_frames;
    if (finish(gfc, &va->encoder) < 0)
        return va->failed;
    va->start = next;
    va->position = va->limit;
    va->limit = 0;
    va->pure = 0;
    va->stage = CUT;
    return 0;
}

static int
flush_out(lame_global_flags * gfp, unsigned char *mp3buf, int mp3buf_size)
{
    lame_internal_flags *const gfc = gfp->internal_flags;
    adapter *const va = gfc->va;
    size_t const queued = va->queue_end - va->queue_start;

    va->flushed = 1;
    if (mp3buf_size == 0)
        return hand_out(va, mp3buf, queued);
    if (mp3buf_size < 0)
        return queued > 0 ? -1 : 0;
    if (queued > (size_t) mp3buf_size && !gfp->velvet_flush_partial) {
        ERRORF(gfc, "Error: the end of the stream needs a buffer of %lu bytes, not %d; call the flush again with one\n",
               (unsigned long) queued, mp3buf_size);
        return -1;
    }
    return hand_out(va, mp3buf, (size_t) mp3buf_size);
}

int
va_flush(lame_global_flags * gfp, unsigned char *mp3buf, int mp3buf_size)
{
    lame_internal_flags *const gfc = gfp->internal_flags;
    adapter *const va = gfc->va;

    if (va->failed)
        return va->failed;
    if (va->stage != DONE) {
        if (finish_stream(gfc) < 0)
            return va->failed;
        save_gain_values(gfc);
        if (gfp->write_id3tag_automatic)
            (void) id3tag_write_v1(gfp);
        if (va->failed)
            return va->failed;
    }
    return flush_out(gfp, mp3buf, mp3buf_size);
}

int
va_flush_nogap(lame_global_flags * gfp, unsigned char *mp3buf, int mp3buf_size)
{
    lame_internal_flags *const gfc = gfp->internal_flags;
    adapter *const va = gfc->va;
    int     rc = 0;

    if (va->failed)
        return va->failed;
    if (va->joins)
        rc = cut_stream(gfc);
    else if (va->stage == OPEN && va->samples > 0)
        rc = finish_stream(gfc);
    if (rc < 0)
        return rc;
    save_gain_values(gfc);
    return flush_out(gfp, mp3buf, mp3buf_size);
}


/* ---------------------------------------------------------------- the tag frame */

int
va_start_file(lame_internal_flags * gfc)
{
    adapter *const va = gfc->va;

    va->continues = va->stage == CUT || (va->stage == OPEN && va->position > 0);
    if (va->stage == OPEN && va->position > 0)
        va->pure = 0;
    va->frames = 0;
    va->bytes = 0;
    va->crc = 0;
    va->seek_used = 0;
    va->seek_stride = 1;
    va->final_size = 0;
    gfc->ov_enc.encoder_padding = 0;
    return gfc->cfg.write_lame_tag ? va_put(gfc, va->blank, va->blank_size) : 0;
}

/* Bytes before frame `i` of `n` equal parts. */
static uint64_t
bytes_before(adapter const *va, uint32_t i, uint32_t n)
{
    uint32_t const frame = (uint32_t) ((uint64_t) i * va->frames / n);
    uint32_t const group = frame / va->seek_stride;
    uint32_t const part = frame % va->seek_stride;
    uint64_t sum = 0;
    uint32_t k;

    for (k = 0; k < group; k++)
        sum += va->seek[k];
    if (part > 0)
        sum += (uint64_t) va->seek[group] * part / Min(va->seek_stride, va->frames - group * va->seek_stride);
    return sum;
}

/* Fills in the tag frame of a file that is a part of a longer stream, which Velvet knows nothing about. */
static size_t
build_tag(lame_internal_flags const *gfc, unsigned char *f)
{
    adapter const *const va = gfc->va;
    velvet_config config = va->config;
    uint64_t total;
    uint32_t stated;
    size_t  size = 0, at;
    int     seek, i;
    int const delay = va->continues ? 0 : DELAY;
    int const padding = gfc->ov_enc.encoder_padding;

    config.sample_rate = config.output_rate;
    if (velvet_part_header(&config, 0, NULL, 0, f, &size) != VELVET_OK || size == 0)
        return 0;
    at = tag_fields(&gfc->cfg, f, &seek);
    total = size + va->bytes;
    /* One less for CBR, where CoreAudio computes the length from it and rounds up. */
    stated = (uint32_t) Min(total - (gfc->cfg.vbr == vbr_off), 0xffffffffu);
    put_be32(f + at - (seek ? 112 : 8), va->frames);
    put_be32(f + at - (seek ? 108 : 4), stated);
    if (seek) {
        for (i = 0; i < 100; i++)
            f[at - 104 + i] = (unsigned char) Min(255, (size + bytes_before(va, i, 100)) * 256 / total);
    }
    f[at + 21] = (unsigned char) (delay >> 4);
    f[at + 22] = (unsigned char) (delay << 4 | padding >> 8);
    f[at + 23] = (unsigned char) padding;
    put_be32(f + at + 28, stated);
    put_be16(f + at + 32, va->crc);
    return size;
}

size_t
va_tag_frame(lame_global_flags const *gfp, unsigned char *buffer, size_t size)
{
    lame_internal_flags const *const gfc = gfp->internal_flags;
    SessionConfig_t const *const cfg = &gfc->cfg;
    adapter const *const va = gfc->va;
    uint16_t crc = 0;
    size_t  n, at;
    int     seek;

    if (!cfg->write_lame_tag || va->frames == 0)
        return 0;
    if (size < va->blank_size)
        return va->blank_size;
    if (buffer == NULL)
        return 0;
    if (va->final_size > 0) {
        n = va->final_size;
        memcpy(buffer, va->final, n);
    }
    else {
        unsigned char f[VELVET_HEADER_MAX];
        n = build_tag(gfc, f);
        if (n == 0 || n > size)
            return 0;
        memcpy(buffer, f, n);
    }
    at = tag_fields(cfg, buffer, &seek);
    if (cfg->findPeakSample) {
        double const peak = gfc->ov_rpg.PeakSample / 32767.0 * 8388608.0 + .5;
        put_be32(buffer + at + 11, peak < 4294967296.0 ? (uint32_t) peak : 0xffffffffu);
    }
    if (cfg->findReplayGain) {
        int const gain = Max(-0x1fe, Min(0x1fe, gfc->ov_rpg.RadioGain));
        /* track gain, determined automatically */
        put_be16(buffer + at + 15, (uint16_t) (0x2c00 | (gain < 0 ? 0x200 | -gain : gain)));
    }
    if (gfp->nogap_total != -1) {
        if (gfp->nogap_current < gfp->nogap_total - 1)
            buffer[at + 19] |= 0x40;
        if (gfp->nogap_current > 0)
            buffer[at + 19] |= 0x80;
    }
    UpdateMusicCRC(&crc, buffer, (int) at + 34);
    put_be16(buffer + at + 34, crc);
    return n;
}


/* ---------------------------------------------------------------- figures */

int
va_queued_bytes(lame_internal_flags const *gfc)
{
    size_t const n = gfc->va->queue_end - gfc->va->queue_start;
    return n < INT_MAX ? (int) n : INT_MAX;
}

int
va_samples_to_encode(lame_internal_flags const *gfc)
{
    adapter const *const va = gfc->va;
    uint64_t const end = va->samples + FIRST_SAMPLE + 1;
    uint64_t const done = va->position * (uint64_t) (PAIR / va->pair_frames);
    return va->stage != DONE && end > done ? (int) Min(INT_MAX, end - done) : 0;
}

int
va_total_frames(lame_global_flags const *gfp)
{
    lame_internal_flags const *const gfc = gfp->internal_flags;
    double const samples = ceil((double) gfp->num_samples * gfc->cfg.samplerate_out / gfc->cfg.samplerate_in);
    double const pairs = ceil((samples + FIRST_SAMPLE + 1) / PAIR);

    if (gfp->num_samples == MAX_U_32_NUM || gfp->num_samples == (0ul - 1ul) || pairs * gfc->va->pair_frames > INT_MAX)
        return 0;               /* unknown */
    return (int) pairs * gfc->va->pair_frames;
}


/* ---------------------------------------------------------------- settings */

static int
velvet_takes(int rate)
{
    static const int rates[] = {
        8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000, 176400, 192000
    };
    size_t  i;
    for (i = 0; i < dimension_of(rates); i++)
        if (rates[i] == rate)
            return 1;
    return 0;
}

/* The bitrates of MPEG-2.5 go as far as those of MPEG-2. */
static int const *
bitrates_at(int rate)
{
    return bitrate_table[rate < 32000 ? 0 : 1];
}

static int
bitrate_index_near(int rate, int kbps)
{
    return BitrateIndex(FindNearestBitrate(kbps, rate < 32000 ? 0 : 1, rate), rate < 32000 ? 0 : 1, rate);
}

static int
refuse(lame_internal_flags * gfc, const char *why)
{
    ERRORF(gfc, "Error: %s\n", why);
    return -1;
}

/* CBR: the bitrate, which may follow from a compression ratio. */
static void
choose_cbr(lame_global_flags * gfp, int channels)
{
    if (gfp->VBR_mean_bitrate_kbps != 128 && gfp->brate == 0)
        gfp->brate = gfp->VBR_mean_bitrate_kbps;
    if (gfp->brate == 0 && EQ(gfp->compression_ratio, 0.0))
        gfp->compression_ratio = 11.025; /* 128 kbps for the sound of a CD */
    if (gfp->compression_ratio > 0) {
        double  kbps;
        if (gfp->samplerate_out == 0)
            gfp->samplerate_out = map2MP3Frequency((int) (0.97 * gfp->samplerate_in));
        kbps = gfp->samplerate_out * 16 * channels / (1.e3 * gfp->compression_ratio);
        gfp->brate = kbps < 1000 ? (int) kbps : 1000;
    }
    if (gfp->samplerate_out)
        gfp->brate = FindNearestBitrate(gfp->brate, gfp->samplerate_out < 32000 ? 0 : 1, gfp->samplerate_out);
    else if (gfp->brate < 28)
        gfp->brate = FindNearestBitrate(gfp->brate, 0, 24000);
    else
        gfp->brate = FindNearestBitrate(gfp->brate, 1, 44100);
}

static int
choose_settings(lame_global_flags * gfp, velvet_config * c)
{
    lame_internal_flags *const gfc = gfp->internal_flags;
    SessionConfig_t *const cfg = &gfc->cfg;
    int     channels, base, i;
    int const *table;

    if (gfp->samplerate_in < 1)
        return refuse(gfc, "the input has no usable sample rate");
    if (gfp->num_channels < 1 || gfp->num_channels > 2)
        return refuse(gfc, "the input has to have one or two channels");
    if (gfp->samplerate_out != 0 && SmpFrqIndex(gfp->samplerate_out, &i) < 0)
        return refuse(gfc, "MP3 has no such output sample rate");

    if (gfp->num_channels == 1)
        gfp->mode = MONO;
    if (gfp->mode == NOT_SET)
        gfp->mode = JOINT_STEREO;
    if (gfp->mode != JOINT_STEREO)
        gfp->force_ms = 0;
    channels = gfp->mode == MONO ? 1 : 2;

    /* modes that never had free format ignore the setting */
    if (gfp->VBR == vbr_abr || gfp->VBR == vbr_rh)
        gfp->free_format = 0;
    if (gfp->free_format)
        return refuse(gfc, "the Velvet encoder makes no free format streams");

    /* Rates: what Velvet does not take is first brought to an MP3 rate. As with LAME, an output rate that is not set is
       never above that of the input. Velvet by itself would take MPEG-1 for a low input rate. */
    base = gfp->samplerate_in;
    if (!velvet_takes(base)) {
        if (gfp->samplerate_out)
            base = gfp->samplerate_out;
        else if (base > 48000)
            base = base % 44100 == 0 ? 44100 : 48000;
        else
            base = Max(8000, floorMP3Frequency(base));
    }
    if (gfp->samplerate_out == 0 && base < 32000)
        gfp->samplerate_out = base;
    *c = velvet_defaults((uint32_t) base, (uint32_t) channels);
    c->threads = gfp->velvet_threads > 0 ? (uint32_t) gfp->velvet_threads : 0;
    c->live = gfp->velvet_live;

    switch (gfp->VBR) {
    case vbr_off:
        choose_cbr(gfp, channels);
        c->mode = VELVET_CBR;
        c->kbps = (uint32_t) gfp->brate;
        break;
    case vbr_abr:
        i = gfp->samplerate_out;
        gfp->VBR_mean_bitrate_kbps = Max(i >= 32000 ? 32 : 8, gfp->VBR_mean_bitrate_kbps);
        gfp->VBR_mean_bitrate_kbps = Min(i == 0 || i >= 32000 ? 320 : i >= 16000 ? 160 : 64, gfp->VBR_mean_bitrate_kbps);
        if (gfp->VBR_min_bitrate_kbps > 0)
            gfp->VBR_mean_bitrate_kbps = Max(gfp->VBR_mean_bitrate_kbps, Min(320, gfp->VBR_min_bitrate_kbps));
        if (gfp->VBR_max_bitrate_kbps > 0)
            gfp->VBR_mean_bitrate_kbps = Min(gfp->VBR_mean_bitrate_kbps, Max(i >= 32000 ? 32 : 8, gfp->VBR_max_bitrate_kbps));
        c->mode = VELVET_ABR;
        c->kbps = (uint32_t) gfp->VBR_mean_bitrate_kbps;
        break;
    default:
        c->mode = VELVET_VBR;
        c->quality = gfp->VBR_q + gfp->VBR_q_frac;
        if (c->quality > 9.999f)
            c->quality = 9.999f;
        break;
    }

    switch (gfp->mode) {
    case STEREO:
        c->stereo = VELVET_LEFT_RIGHT;
        break;
    case DUAL_CHANNEL:
        c->stereo = VELVET_DUAL;
        break;
    default:
        c->stereo = gfp->force_ms ? VELVET_MID_SIDE : VELVET_JOINT;
        break;
    }
    /* -1 turns the filter off: then everything that the stream can hold passes */
    c->lowpass = gfp->lowpassfreq < 0 ? 24000.0f : (float) gfp->lowpassfreq;
    c->highpass = gfp->highpassfreq > 0 ? (float) gfp->highpassfreq : 0.0f;
    if (gfp->disable_reservoir)
        c->flags |= VELVET_NO_RESERVOIR;
    if (gfp->error_protection)
        c->flags |= VELVET_CRC;
    if (gfp->copyright)
        c->flags |= VELVET_COPYRIGHT;
    if (!gfp->original)
        c->flags |= VELVET_COPY;
    if (gfp->extension)
        c->flags |= VELVET_PRIVATE;
    if (gfp->emphasis == 1)
        c->flags |= VELVET_EMPHASIS_50_15;
    else if (gfp->emphasis == 3)
        c->flags |= VELVET_EMPHASIS_J17;
    else if (gfp->emphasis != 0)
        return refuse(gfc, "emphasis 2 is reserved");

    /* the limits of the bitrate need the output rate, which Velvet knows */
    if (gfp->samplerate_out == 0) {
        velvet_status status;
        velvet_encoder *const e = velvet_new(c, &status);
        if (e == NULL)
            return refuse(gfc, velvet_error_text(status));
        gfp->samplerate_out = (int) velvet_output_rate(e);
        velvet_free(e);
    }
    c->output_rate = (uint32_t) gfp->samplerate_out;
    if (!velvet_takes(gfp->samplerate_in))
        c->sample_rate = c->output_rate;
    if (gfp->samplerate_out > MAX_UPSAMPLING_RATIO * (double) gfp->samplerate_in)
        return refuse(gfc, "the output sample rate is too far above that of the input");

    table = bitrates_at(gfp->samplerate_out);
    cfg->vbr_min_bitrate_index = 1;
    cfg->vbr_max_bitrate_index = 14;
    if (gfp->VBR == vbr_abr) {
        gfp->VBR_mean_bitrate_kbps = Min(table[14], gfp->VBR_mean_bitrate_kbps);
        c->kbps = (uint32_t) gfp->VBR_mean_bitrate_kbps;
    }
    if (gfp->VBR != vbr_off) {
        /* Velvet takes only the bitrates of the table: the next one outwards */
        int     low = 1, high = 14;
        int const min = gfp->VBR_min_bitrate_kbps, max = gfp->VBR_max_bitrate_kbps;
        if (min > 0) {
            while (low < 14 && table[low + 1] <= min)
                low++;
            c->min_kbps = (uint32_t) table[low];
        }
        if (max > 0) {
            while (high > 1 && table[high - 1] >= max)
                high--;
            c->max_kbps = (uint32_t) table[high];
        }
        if (low > high || (min > 0 && max > 0 && min > max)) {
            ERRORF(gfc, "Error: the minimum bitrate of %d kbps is above the maximum of %d kbps\n", min, max);
            return -1;
        }
        cfg->vbr_min_bitrate_index = low;
        cfg->vbr_max_bitrate_index = high;
        gfp->VBR_min_bitrate_kbps = table[low];
        gfp->VBR_max_bitrate_kbps = table[high];
    }
    return 0;
}

/* Limits what a flush has to write. That is what Velvet holds back, and also an ID3v1 tag and the end of what the
   resampler of FLAME holds: for these a little less is left to Velvet, if the settings allow it. */
static void
limit_flush(lame_global_flags const *gfp, adapter * va)
{
    lame_internal_flags const *const gfc = gfp->internal_flags;
    uint32_t const limit = (uint32_t) gfp->velvet_max_flush;
    uint32_t extra = 0;

    va->config.max_finish = limit;
    if (gfp->write_id3tag_automatic && (gfc->tag_spec.flags & CHANGED_FLAG) && !(gfc->tag_spec.flags & V2_ONLY_FLAG))
        extra += 128;
    if (va->flame_resamples)
        extra += MAX_FRAME;
    if (limit > extra && extra > 0) {
        velvet_status status;
        velvet_encoder *e;
        va->config.max_finish = limit - extra;
        e = velvet_new(&va->config, &status);
        if (e == NULL)
            va->config.max_finish = limit;
        velvet_free(e);
    }
}

/* What the rest of the library reads: the getters, the statistics, the resampler and the analysis. */
static void
fill_session(lame_global_flags * gfp, velvet_config const *c)
{
    lame_internal_flags *const gfc = gfp->internal_flags;
    SessionConfig_t *const cfg = &gfc->cfg;
    double  s[2];

    cfg->samplerate_in = gfp->samplerate_in;
    cfg->samplerate_out = gfp->samplerate_out;
    cfg->samplerate_index = SmpFrqIndex(cfg->samplerate_out, &cfg->version);
    cfg->mode_gr = cfg->version == 1 ? 2 : 1;
    cfg->channels_in = gfp->num_channels;
    cfg->channels_out = (int) c->channels;
    cfg->mode = gfp->mode;
    cfg->force_ms = gfp->force_ms;
    cfg->vbr = gfp->VBR;
    cfg->free_format = 0;
    cfg->error_protection = gfp->error_protection;
    cfg->copyright = gfp->copyright;
    cfg->original = gfp->original;
    cfg->extension = gfp->extension;
    cfg->emphasis = gfp->emphasis;
    cfg->disable_reservoir = gfp->disable_reservoir;
    cfg->preset = gfp->preset;
    cfg->sideinfo_len = (cfg->version == 1 ? (cfg->channels_out == 1 ? 21 : 36) : (cfg->channels_out == 1 ? 13 : 21))
        + (cfg->error_protection ? 2 : 0);
    cfg->analysis = gfp->analysis;
    cfg->write_lame_tag = gfp->write_lame_tag && !gfp->analysis && gfc->pinfo == NULL;
    gfp->write_lame_tag = cfg->write_lame_tag;

    if (cfg->vbr == vbr_off) {
        gfc->ov_enc.bitrate_index = bitrate_index_near(cfg->samplerate_out, gfp->brate);
        gfp->VBR_mean_bitrate_kbps = gfp->brate;
    }
    else {
        gfc->ov_enc.bitrate_index = 1;
    }
    cfg->avg_bitrate = gfp->brate;
    cfg->vbr_avg_bitrate_kbps = gfp->VBR_mean_bitrate_kbps;
    if (cfg->vbr == vbr_off || cfg->vbr == vbr_abr) {
        gfp->compression_ratio = cfg->samplerate_out * 16 * cfg->channels_out
            / (1.e3 * (cfg->vbr == vbr_off ? gfp->brate : gfp->VBR_mean_bitrate_kbps));
    }
    else {
        static const float ratio[] = { 5.7f, 6.5f, 7.3f, 8.2f, 10, 11.9f, 13, 14, 15, 16.5f };
        gfp->compression_ratio = ratio[Max(0, Min(9, gfp->VBR_q))];
    }
    cfg->compression_ratio = gfp->compression_ratio;
    if (gfp->quality < 0)
        gfp->quality = 3;     /* what the getter returned so far */

    /* Settings that Velvet has no use for. As before, what was not set reads as a default after the start. */
    if (gfp->short_blocks == short_block_not_set)
        gfp->short_blocks = short_block_coupled;
    if (gfp->quant_comp < 0)
        gfp->quant_comp = 1;
    if (gfp->quant_comp_short < 0)
        gfp->quant_comp_short = 0;
    if (gfp->msfix < 0)
        gfp->msfix = 0;
    if (gfp->ATHtype < 0)
        gfp->ATHtype = 4;
    if (gfp->athaa_type < 0)
        gfp->athaa_type = 3;
    if (gfp->interChRatio < 0)
        gfp->interChRatio = 0;
    if (gfp->useTemporal < 0)
        gfp->useTemporal = 1;

    /* The presets for CBR and ABR turn the input down a little, against clipping by LAME's own encoder. */
    gfp->scale = gfp->user_scale;
    s[0] = (double) gfp->scale * gfp->scale_left;
    s[1] = (double) gfp->scale * gfp->scale_right;
    memset(cfg->pcm_transform, 0, sizeof(cfg->pcm_transform));
    if (cfg->channels_in == 2 && cfg->channels_out == 1) {
        cfg->pcm_transform[0][0] = (FLOAT) (0.5 * s[0]);
        cfg->pcm_transform[0][1] = (FLOAT) (0.5 * s[1]);
    }
    else {
        cfg->pcm_transform[0][0] = (FLOAT) s[0];
        cfg->pcm_transform[1][1] = (FLOAT) s[1];
    }

    cfg->findReplayGain = gfp->findReplayGain;
    cfg->decode_on_the_fly = gfp->decode_on_the_fly;
    cfg->findPeakSample = gfp->decode_on_the_fly;
}

static int
make_encoders(lame_global_flags * gfp)
{
    lame_internal_flags *const gfc = gfp->internal_flags;
    adapter *const va = gfc->va;
    velvet_status status = VELVET_OK;
    velvet_encoder *first;
    velvet_config config;
    int const n = gfp->flame.reset_frame;

    va->stage = OPEN;
    va->pure = 1;
    first = new_whole(va, &status);
    if (first == NULL)
        return refuse(gfc, velvet_error_text(status));
    if (velvet_output_size(first) > sizeof(va->blank)) {
        velvet_free(first);
        return refuse(gfc, "the encoder returned a tag frame that is too large");
    }
    va->blank_size = velvet_output_size(first);
    memcpy(va->blank, velvet_output(first), va->blank_size);
    gfc->cfg.lowpassfreq = (int) (velvet_lowpass(first) + 0.5f);
    if (n <= 0) {
        va->encoder = first;
        return 0;
    }
    /* Frame n is to take nothing from the frames before it: that is where a part can start. The frames before it are
       a part as well, so that the caller gets the number that it counts on. */
    velvet_free(first);
    if (!va->joins)
        return refuse(gfc, "the option \"reset_frame\" needs an output at the sample rate of the input");
    if (n % va->pair_frames != 0)
        return refuse(gfc, "the option \"reset_frame\" has to be even below 32 kHz");
    va->pure = 0;
    va->start = (uint64_t) (n / va->pair_frames);
    va->head_end = va->start * PAIR;
    /* This one ends long before the flush, so it needs no limit. Besides, in Velvet 0.2.0 a part with an end can lack its
       last frames if it is made with a limit and VBR. */
    config = va->config;
    config.max_finish = 0;
    va->head = velvet_new_part(&config, 0, va->head_end, &status);
    if (va->head != NULL)
        va->encoder = velvet_new_part(&va->config, va->head_end, VELVET_TO_THE_END, &status);
    return va->encoder != NULL ? 0 : refuse(gfc, velvet_error_text(status));
}

int
va_init_params(lame_global_flags * gfp)
{
    lame_internal_flags *const gfc = gfp->internal_flags;
    adapter *va;
    int     ch;

    gfc->class_id = LAME_ID;
    gfc->lame_init_params_successful = 0;
    gfc->report_msg = gfp->report.msgf;
    gfc->report_dbg = gfp->report.debugf;
    gfc->report_err = gfp->report.errorf;
    gfc->bs.buf_byte_idx = -1;

    va = gfc->va = lame_calloc(adapter, 1);
    if (va == NULL)
        return -1;
    va->seek = lame_calloc(uint32_t, SEEK_GROUPS);
    if (va->seek == NULL)
        return -1;
    if (choose_settings(gfp, &va->config) < 0)
        return -1;
    fill_session(gfp, &va->config);
    va->flame_resamples = !velvet_takes(gfp->samplerate_in) && gfc->cfg.samplerate_in != gfc->cfg.samplerate_out;
    va->joins = va->config.sample_rate == va->config.output_rate;
    va->pair_frames = gfc->cfg.version == 1 ? 1 : 2;
    limit_flush(gfp, va);
    if (va->joins) {
        for (ch = 0; ch < 2; ch++) {
            va->history[ch] = lame_calloc(float, 2 * HISTORY);
            if (va->history[ch] == NULL)
                return -1;
        }
    }
    if (make_encoders(gfp) < 0)
        return -1;
    gfc->cfg.highpassfreq = gfp->highpassfreq;
    if (gfp->lowpassfreq == 0)
        gfp->lowpassfreq = gfc->cfg.lowpassfreq;
    gfp->lowpassfreq = Min(gfp->lowpassfreq, gfp->samplerate_out / 2);

    if (gfc->cfg.findReplayGain)
        (void) InitGainAnalysis(gfc->sv_rpg.rgdata, gfc->cfg.samplerate_out);
#ifdef HAVE_MPG123
    if (gfc->cfg.decode_on_the_fly && !gfp->decode_only) {
        gfc->hip = hip_decode_init();
        if (gfc->hip == 0)
            return refuse(gfc, "could not start the decoder that measures the encoded output");
        hip_set_errorf(gfc->hip, gfp->report.errorf);
        hip_set_debugf(gfc->hip, gfp->report.debugf);
        hip_set_msgf(gfc->hip, gfp->report.msgf);
    }
#endif
    (void) lame_init_bitstream(gfp);
    if (va->failed)
        return -1;
    gfc->ov_enc.encoder_delay = DELAY;
    gfc->sv_enc.mf_size = 0;    /* fill_buffer() writes behind what is there */
    gfc->lame_init_params_successful = 1;
    return 0;
}

void
va_free(lame_internal_flags * gfc)
{
    adapter *const va = gfc->va;

    if (va == NULL)
        return;
    if (va->flushed && va->queue_end > va->queue_start) {
        ERRORF(gfc, "Error: the last %lu bytes of the MP3 stream are lost: the buffer given to the flush was too"
               " small, and nobody asked for the rest\n", (unsigned long) (va->queue_end - va->queue_start));
    }
    velvet_free(va->head);
    velvet_free(va->encoder);
    free(va->history[0]);
    free(va->history[1]);
    free(va->queue);
    free(va->seek);
    free(va);
    gfc->va = NULL;
}

#endif /* HAVE_VELVET */
