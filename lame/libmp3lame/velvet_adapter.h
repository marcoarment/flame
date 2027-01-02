/*
 * velvet_adapter.h: the Velvet MP3 encoder behind LAME's API.
 *
 * Written for FLAME (https://github.com/marcoarment/flame) in 2027. Like the rest of this library it is under the
 * GNU Library General Public License, version 2 or later; see COPYING. Velvet MP3 itself, in ../velvet, is public
 * domain (CC0-1.0 OR 0BSD).
 */
#ifndef LAME_VELVET_ADAPTER_H
#define LAME_VELVET_ADAPTER_H

#include <stddef.h>
#include "lame.h"

struct lame_internal_flags;
struct velvet_adapter;

#ifdef HAVE_VELVET

/* All of these, but for the first, need an instance that va_init_params() has set up: gfc->va is then not null. */
int     va_init_params(lame_global_flags * gfp);

/* Takes the samples in gfc->sv_enc.in_buffer_0 and _1, with a full scale of 32768. */
int     va_encode(struct lame_internal_flags *gfc, int nsamples, unsigned char *mp3buf, int mp3buf_size);
int     va_flush(lame_global_flags * gfp, unsigned char *mp3buf, int mp3buf_size);
int     va_flush_nogap(lame_global_flags * gfp, unsigned char *mp3buf, int mp3buf_size);

/* Starts the next file: resets what the tag frame describes, and writes its placeholder. */
int     va_start_file(struct lame_internal_flags *gfc);

/* Puts bytes that are not audio, such as an ID3 tag, into the stream. */
int     va_put(struct lame_internal_flags *gfc, unsigned char const *data, size_t size);
size_t  va_tag_frame(lame_global_flags const *gfp, unsigned char *buffer, size_t size);

int     va_queued_bytes(struct lame_internal_flags const *gfc);
int     va_samples_to_encode(struct lame_internal_flags const *gfc);
int     va_total_frames(lame_global_flags const *gfp);
void    va_free(struct lame_internal_flags *gfc);

#endif
#endif
