/**
 * @file
 * @brief Makes the tests of a file run with LAME's own encoder, for tests that look at its inside or at what only it
 *        can do (free format, for example). Include this after lame.h, and after lame.c where a test includes that.
 */
#ifndef LAME_TEST_OLD_ENCODER_H
#define LAME_TEST_OLD_ENCODER_H

static lame_t
old_encoder_init(void)
{
    lame_t const gfp = lame_init();

    if (gfp != NULL)
        (void) lame_set_flame_option(gfp, "velvet", 0);
    return gfp;
}

#define lame_init old_encoder_init

#endif /* LAME_TEST_OLD_ENCODER_H */
