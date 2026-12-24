/**
 * @file
 * @brief Arena allocator: one block of memory handed out piece by piece and released all at once.
 */
#ifndef ARENA_H
#define ARENA_H
#include <stddef.h>
#include <stdint.h>

/** Bytes in a megabyte. */
#define MB (1024 * 1024)

/** A block of memory that is filled from the start. */
typedef struct {
    size_t capacity;  ///< Size of the buffer in bytes
    size_t used;      ///< Bytes handed out; setting it back frees what came after
    uint8_t *buffer;  ///< The memory, owned by the arena
} Arena;

/**
 * Creates an arena.
 * @param capacity  Size in bytes.
 * @return The arena, to free with arenaFree(), or NULL with a message if out of memory.
 */
Arena* arenaInit(size_t capacity);
/**
 * Takes memory from the arena, set to zero. Sizes are rounded up to a multiple of 8 bytes.
 * @param arena  Arena to take from.
 * @param size  Bytes.
 * @return Memory that belongs to the arena and must not be freed, or NULL with a message if it is full.
 */
void* arenaAlloc(Arena *arena, size_t size);
/** Makes all the memory available again. Everything allocated from the arena becomes invalid. */
void arenaReset(Arena *arena);
/** Frees the arena and everything in it. NULL is allowed. */
void arenaFree(Arena *arena);
/** Bytes that are still free. */
size_t arenaRemainingCapacity(Arena *arena);

#endif