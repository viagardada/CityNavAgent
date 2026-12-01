/* Process-local HDR fix for the SHA256-pinned AirVLN env_1 executable.
 * Only DepthPlanar/DepthPerspective change from FinalColorLDR (2) to
 * FinalColorHDR (8); RGB and DepthVis keep the original capture source.
 */
#define _GNU_SOURCE
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef void (*begin_play_fn)(void *);
static begin_play_fn original_begin_play;

static void fail(const char *reason) {
    fprintf(stderr, "CITYNAV_DEPTH_HDR: %s\n", reason);
    _exit(78);
}

static void depth_begin_play(void *camera) {
    original_begin_play(camera);
    unsigned char *object = camera;
    void **captures = *(void ***)(object + 0x820);
    int count = *(int *)(object + 0x828);
    if (!captures || count != 10 || !captures[1] || !captures[2])
        fail("unexpected camera layout");
    for (int type = 1; type <= 2; ++type) {
        unsigned char *source = (unsigned char *)captures[type] + 0x1f2;
        if (*source != 2)
            fail("unexpected original capture source");
        *source = 8;
    }
    fprintf(stderr, "CITYNAV_DEPTH_HDR: DepthPlanar/DepthPerspective use FinalColorHDR\n");
}

__attribute__((constructor)) static void install_depth_fix(void) {
    const char *enabled = getenv("CITYNAV_DEPTH_HDR");
    if (!enabled || strcmp(enabled, "1") != 0)
        return;
    char executable[PATH_MAX];
    ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (length <= 0)
        fail("cannot identify executable");
    executable[length] = '\0';
    const char *name = strrchr(executable, '/');
    if (!name || strcmp(name + 1, "AirVLN-Linux-Shipping") != 0)
        return; /* Child utilities may inherit LD_PRELOAD. */
    /* The launcher checks the complete executable SHA256. Also verify
     * the mapped instructions and vtable before applying this exact ABI.
     */
    const unsigned char expected[] = {0xc6, 0x80, 0xf2, 0x01, 0, 0, 0x02};
    if (memcmp((const void *)0x229e3db, expected, sizeof(expected)) != 0)
        fail("unsupported executable instructions");
    uintptr_t *slot = (uintptr_t *)0xa0dd30 + 106;
    if (*slot != 0x229e2f0)
        fail("unsupported APIPCamera vtable");
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
        fail("cannot determine page size");
    void *page = (void *)((uintptr_t)slot & ~((uintptr_t)page_size - 1));
    if (mprotect(page, (size_t)page_size, PROT_READ | PROT_WRITE) != 0)
        fail("cannot update process-local vtable");
    original_begin_play = (begin_play_fn)*slot;
    *slot = (uintptr_t)depth_begin_play;
    if (mprotect(page, (size_t)page_size, PROT_READ) != 0)
        fail("cannot restore read-only vtable protection");
}
