/* Velvet MP3. Public domain (CC0-1.0), or 0BSD at your option.
 *
 *   velvet_config c = velvet_defaults(44100, 2);
 *   c.mode = VELVET_CBR; c.kbps = 128;
 *   velvet_status status;
 *   velvet_encoder *e = velvet_new(&c, &status);
 *   if (!e) fail(velvet_error_text(status));
 *   while (there is input) {
 *       status = velvet_push_interleaved(e, samples, frames);
 *       if (status != VELVET_OK) break;
 *       write(file, velvet_output(e), velvet_output_size(e));
 *   }
 *   if (status == VELVET_OK) status = velvet_finish(e);
 *   if (status == VELVET_OK) {
 *       write(file, velvet_output(e), velvet_output_size(e));
 *       seek to the start of the file, then
 *       write(file, velvet_header(e), velvet_header_size(e));     (skip this for a live stream)
 *   }
 *   velvet_free(e);
 *
 * An encoder may move between threads, but only one may use it at a time. */
#ifndef VELVETMP3_H
#define VELVETMP3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct velvet_encoder velvet_encoder;

typedef enum {
    VELVET_CBR = 0, /* MPEG-1: 32 40 48 56 64 80 96 112 128 160 192 224 256 320
                       MPEG-2/2.5: 8 16 24 32 40 48 56 64 80 96 112 128 144 160 */
    VELVET_ABR = 1, /* average kbps: MPEG-1 32 to 320, MPEG-2/2.5 8 to 160 */
    VELVET_VBR = 2  /* constant quality: `quality` from 0 (best) to below 10 (smallest), sized like LAME's -V */
} velvet_mode;

typedef enum {
    VELVET_OK = 0,
    VELVET_BAD_CHANNELS = 1,    /* not 1 or 2 */
    VELVET_BAD_SAMPLE_RATE = 2, /* see velvet_config */
    VELVET_BAD_BITRATE = 3,
    VELVET_BAD_QUALITY = 4,
    VELVET_BAD_CALL = 5,     /* null pointer, impossible size, or a call after velvet_finish */
    VELVET_INTERNAL_ERROR = 6, /* a bug; the encoder can only be freed */
    VELVET_BAD_TAG = 7,      /* see velvet_tag */
    VELVET_BAD_PART = 8,     /* see velvet_new_part */
    VELVET_BAD_OPTION = 9    /* a field behind output_rate in velvet_config */
} velvet_status;

typedef enum {
    VELVET_JOINT = 0,      /* the better of left/right and mid/side for each frame */
    VELVET_LEFT_RIGHT = 1,
    VELVET_MID_SIDE = 2,
    VELVET_DUAL = 3        /* left/right, marked as two independent channels such as two languages */
} velvet_stereo;

enum { /* flags, to be added up */
    VELVET_NO_RESERVOIR = 1,    /* no frame uses room that others left; costs much quality with CBR */
    VELVET_CRC = 2,             /* a checksum of two bytes in each frame */
    VELVET_COPYRIGHT = 4,       /* these only set bits in the header */
    VELVET_COPY = 8,            /* not an original */
    VELVET_PRIVATE = 16,
    VELVET_EMPHASIS_50_15 = 32, /* at most one of these two; the samples are not changed */
    VELVET_EMPHASIS_J17 = 64
};

/* Start from velvet_defaults: later versions may add fields at the end. */
typedef struct {
    uint32_t sample_rate; /* of the input: 8000 11025 12000 16000 22050 24000 32000 44100 48000 64000 88200 96000
                             176400 192000 */
    uint32_t channels;
    int32_t mode; /* velvet_mode */
    uint32_t kbps;
    float quality;
    uint32_t threads; /* the most to use, 0: one per processor core. Fewer work where more would not pay, as with
                         `live`. The output is the same for any number. */
    int32_t live;     /* not 0: delay the output by about one second instead of six, at a small loss in quality */
    uint32_t output_rate; /* MPEG-1: 32000 44100 48000, MPEG-2: 16000 22050 24000, MPEG-2.5: 8000 11025 12000.
                             0 selects MPEG-1 when the requested bitrate allows it. */
    /* What few streams need; 0 is right for nearly all, and most other choices cost quality. */
    int32_t stereo;    /* velvet_stereo; of no meaning with one channel */
    float lowpass;     /* highest frequency in Hz; 0 chooses it by the bitrate */
    float highpass;    /* removes what is below this frequency in Hz, with 24 dB per octave; 0: nothing */
    uint32_t min_kbps; /* limits for the frames of VBR and ABR, ignored with CBR: bitrates as for CBR, on the two */
    uint32_t max_kbps; /* sides of the target of ABR; 0: no limit */
    uint32_t flags;    /* VELVET_NO_RESERVOIR and so on */
    /* If not 0, velvet_finish gives at most this many bytes, whatever the length of the input and however it was pushed:
     * for callers with a buffer of a fixed size. That counts all that did not come out of the pushes, but not
     * velvet_header. The encoder holds back only as many frames as fit, so the output also comes sooner, at a small loss
     * in quality. `live` still applies if it holds back less.
     *
     * 7200 is possible with every mode, bitrate and sample rate. A limit that is too small for the settings gives
     * VELVET_BAD_OPTION. VBR and ABR count with frames of `max_kbps`. Where those leave too little room they are made
     * smaller: with 7200 bytes only for VBR at 8000 Hz, to 128 kbps. Where the reservoir leaves too little room, there
     * is none: with 7200 bytes only for CBR of 144 kbps at 8000 Hz. */
    uint32_t max_finish;
} velvet_config;

/* VBR quality 2, all cores, automatic output rate. */
velvet_config velvet_defaults(uint32_t sample_rate, uint32_t channels);

/* Null if the configuration is not valid; `status` (may be null) says why. */
velvet_encoder *velvet_new(const velvet_config *config, velvet_status *status);

/* Encodes a part of a longer stream, so that parts can be made on their own, in any order or at the same time.
 * Written one after the other, with nothing between them, they are one stream with the timing and the number of frames
 * of an encoding in one go. Positions are samples per channel of the whole input. `start` and `end` must be multiples
 * of VELVET_PART_STEP; the last part has an `end` of VELVET_TO_THE_END and ends with its input.
 *
 * Push the input from VELVET_PART_BEFORE samples before `start` (or from 0 where there are fewer) to
 * VELVET_PART_AFTER samples after `end` (or as far as there is any), then call velvet_finish. The output holds only
 * the frames of the part; what comes before and after is listened to. velvet_header stays empty: see
 * velvet_part_header. The sample rate of the output must be that of the input. `max_finish` holds for a part that gets
 * all this input.
 *
 * A part with VELVET_TO_THE_END whose `start` turns out to be behind the last frame of the stream is no error:
 * velvet_finish succeeds with no output. The stream ends with the frame that holds the last sample and the delay of
 * 1633 samples, so a part that starts up to that far behind the input still has output.
 *
 * No part uses bits that another has saved, so a join costs least in a quiet passage. */
#define VELVET_PART_STEP 1152
#define VELVET_PART_BEFORE (128 * 1152)
#define VELVET_PART_AFTER 1152
#define VELVET_TO_THE_END UINT64_MAX
velvet_encoder *velvet_new_part(const velvet_config *config, uint64_t start, uint64_t end, velvet_status *status);

/* The frame to be written in front of the joined parts. It gives players the length, exact seeking, and gapless
 * playback. `config` as for the parts, `samples` the length of the whole input, `audio` all parts joined. `header` must
 * have room for VELVET_HEADER_MAX bytes. */
#define VELVET_HEADER_MAX 1440
velvet_status velvet_part_header(const velvet_config *config, uint64_t samples, const uint8_t *audio, size_t size,
                                 uint8_t *header, size_t *header_size);

/* `frames`: samples per channel. Floats have a full scale of 1; samples beyond it are clipped. Every push replaces
 * the output, also one that fails: then the output is empty, so nothing is written twice. Only a push after
 * velvet_finish changes nothing. */
velvet_status velvet_push(velvet_encoder *e, const float *left, const float *right, size_t frames); /* right: null for mono */
velvet_status velvet_push_interleaved(velvet_encoder *e, const float *pcm, size_t frames);
velvet_status velvet_push_interleaved_i16(velvet_encoder *e, const int16_t *pcm, size_t frames);

/* Encodes what is left. After this only the output and the header may be read, and both stay as they are until
 * velvet_free: further pushes and a second velvet_finish return VELVET_BAD_CALL and change nothing. */
velvet_status velvet_finish(velvet_encoder *e);

/* What the last push or finish produced; often empty. The pointer is valid until the next push or finish with this
 * encoder. After VELVET_INTERNAL_ERROR the output is not the whole of what that call should have produced. */
const uint8_t *velvet_output(const velvet_encoder *e);
size_t velvet_output_size(const velvet_encoder *e);

/* After velvet_finish: bytes that replace the first ones of the stream. They give players the length, exact
 * seeking, and gapless playback. Empty before, and if velvet_finish failed. */
const uint8_t *velvet_header(const velvet_encoder *e);
size_t velvet_header_size(const velvet_encoder *e);

/* Sample rate of the stream. */
uint32_t velvet_output_rate(const velvet_encoder *e);

/* Highest frequency in Hz that the stream holds: `lowpass`, or the one that the encoder has chosen. */
float velvet_lowpass(const velvet_encoder *e);

void velvet_free(velvet_encoder *e); /* null is fine */

const char *velvet_error_text(velvet_status status);

/* An ID3v2.3 tag, to be written in front of the stream. Text is UTF-8. */
typedef struct velvet_tag velvet_tag;

velvet_tag *velvet_tag_new(void); /* null only after an internal error; the functions below then return VELVET_BAD_CALL */

/* A text by the name of its frame: "TIT2" title, "TPE1" artist, "TALB" album, "TYER" year, "TRCK" track, "TCON"
 * genre, "COMM" comment, or any other text frame but TXXX. */
velvet_status velvet_tag_text(velvet_tag *t, const char *name, const char *text);

/* A JPEG or PNG file. */
velvet_status velvet_tag_cover(velvet_tag *t, const uint8_t *image, size_t size);

/* A chapter, in any order; it ends where the next one starts. `link` and `image` may be null. */
velvet_status velvet_tag_chapter(velvet_tag *t, uint32_t start_ms, const char *title, const char *link, const uint8_t *image,
                             size_t size);

/* The tag; null if it is too big or `t` is null. Valid until the next call with this tag. The duration is where the
 * last chapter ends. It does not change the size, so a tag with a guess can be overwritten after encoding. */
const uint8_t *velvet_tag_bytes(velvet_tag *t, uint32_t duration_ms, size_t *size);

void velvet_tag_free(velvet_tag *t); /* null is fine */

#ifdef __cplusplus
}
#endif
#endif
